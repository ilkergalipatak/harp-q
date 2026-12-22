"""Real-time request audit log, GPU hierarchy tracker, and SSE broadcaster for HARP-Q.

Zero third-party dependencies. Never blocks inference threads: slow SSE subscribers
simply drop oldest queued events while active API requests proceed at full speed.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class LiveTelemetryBus:
    """Thread-safe ring buffers + non-blocking SSE fan-out for live HARP-Q observability."""

    def __init__(self, *, max_logs: int = 500, max_disc_ops: int = 240) -> None:
        self._lock = threading.Lock()
        self._max_logs = max(32, int(max_logs))
        self._max_disc_ops = max(32, int(max_disc_ops))

        self._seq = 0
        self._op_seq = 0
        self._logs: deque[dict[str, Any]] = deque(maxlen=self._max_logs)
        self._logs_by_id: dict[str, dict[str, Any]] = {}
        self._disc_ops: deque[dict[str, Any]] = deque(maxlen=self._max_disc_ops)
        self._gpu_slots: dict[int, dict[str, Any]] = {}
        self._gpu_prev_counters: dict[int, dict[str, float]] = {}

        # Aggregate lifetime counters
        self._total_requests = 0
        self._total_errors = 0
        self._total_429 = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_ple_odirect_mb = 0.0
        self._total_emb_odirect_mb = 0.0
        self._total_ssd_odirect_mb = 0.0
        self._total_evictions = 0
        self._total_model_swaps = 0
        self._ip_stats: dict[str, dict[str, Any]] = {}

        # Active SSE subscriber queues
        self._sub_lock = threading.Lock()
        self._subscribers: dict[str, queue.Queue[tuple[str, dict[str, Any]]]] = {}

    # ------------------------------------------------------------------
    # SSE pub/sub (strictly non-blocking)
    # ------------------------------------------------------------------
    def subscribe(self) -> tuple[str, queue.Queue[tuple[str, dict[str, Any]]]]:
        sub_id = uuid.uuid4().hex[:12]
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=128)
        with self._sub_lock:
            self._subscribers[sub_id] = q
        return sub_id, q

    def unsubscribe(self, sub_id: str) -> None:
        with self._sub_lock:
            self._subscribers.pop(sub_id, None)

    def subscriber_count(self) -> int:
        with self._sub_lock:
            return len(self._subscribers)

    def broadcast(self, event_name: str, payload: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subscribers.values())
        for q in subs:
            try:
                q.put_nowait((event_name, payload))
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait((event_name, payload))
                except queue.Full:
                    pass

    # ------------------------------------------------------------------
    # Request audit log lifecycle
    # ------------------------------------------------------------------
    def _touch_ip_unlocked(self, ip: str, *, active_delta: int = 0, is_new: bool = False, status: int | None = None, prompt_t: int = 0, comp_t: int = 0) -> None:
        st = self._ip_stats.get(ip)
        if st is None:
            st = {
                "ip": ip,
                "requests": 0,
                "active": 0,
                "errors": 0,
                "rate_limited": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "last_seen": _iso_now(),
                "last_ts": time.time(),
            }
            self._ip_stats[ip] = st
        if is_new:
            st["requests"] += 1
        st["active"] = max(0, int(st["active"]) + active_delta)
        if status is not None and status >= 400:
            st["errors"] += 1
            if status == 429:
                st["rate_limited"] += 1
        st["prompt_tokens"] += max(0, int(prompt_t))
        st["completion_tokens"] += max(0, int(comp_t))
        st["last_seen"] = _iso_now()
        st["last_ts"] = time.time()

    def begin_request(
        self,
        *,
        req_id: str | None = None,
        ip: str,
        raw_ip: str = "",
        client_id: str = "",
        method: str = "POST",
        path: str = "/v1/chat/completions",
        api_flavor: str = "openai",
        model: str = "",
        stream: bool = False,
        has_tools: bool = False,
        user_agent: str = "",
    ) -> dict[str, Any]:
        rid = req_id or f"req-{uuid.uuid4().hex[:10]}"
        clean_ip = (ip or "unknown").strip() or "unknown"
        now_t = time.time()
        entry: dict[str, Any] = {
            "seq": 0,
            "req_id": rid,
            "ts": _iso_now(),
            "started_at": now_t,
            "ip": clean_ip,
            "raw_ip": (raw_ip or clean_ip).strip(),
            "client_id": (client_id or clean_ip).strip(),
            "method": method,
            "path": path,
            "api_flavor": api_flavor,
            "model": model,
            "gpu_id": None,
            "stream": bool(stream),
            "has_tools": bool(has_tools),
            "tool_calls_count": 0,
            "state": "queued",
            "status": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "ttft_ms": 0.0,
            "steady_tok_s": 0.0,
            "queue_wait_ms": 0.0,
            "duration_ms": 0.0,
            "finish_reason": "",
            "error": "",
            "user_agent": (user_agent or "")[:120],
            "ple_odirect_mb": 0.0,
            "kv_committed_gb": 0.0,
            "_finalized": False,
        }
        with self._lock:
            self._seq += 1
            entry["seq"] = self._seq
            self._total_requests += 1
            if len(self._logs) == self._logs.maxlen and self._logs:
                oldest = self._logs[0]
                self._logs_by_id.pop(oldest["req_id"], None)
            self._logs.append(entry)
            self._logs_by_id[rid] = entry
            self._touch_ip_unlocked(clean_ip, active_delta=1, is_new=True)
            snap = {k: v for k, v in entry.items() if not k.startswith("_")}
        self.broadcast("req_update", snap)
        return snap

    def update_request(self, req_id: str, **fields: Any) -> dict[str, Any] | None:
        snap: dict[str, Any] | None = None
        with self._lock:
            entry = self._logs_by_id.get(req_id)
            if entry is None:
                return None
            was_final = bool(entry.get("_finalized", False))
            for k, v in fields.items():
                if v is not None and not k.startswith("_"):
                    entry[k] = v
            now_t = time.time()
            entry["duration_ms"] = round((now_t - float(entry["started_at"])) * 1000.0, 1)

            new_state = str(entry.get("state", ""))
            is_terminal = new_state in ("done", "error", "rejected", "canceled")
            if is_terminal and not was_final:
                entry["_finalized"] = True
                st_code = int(entry.get("status") or (200 if new_state == "done" else 500))
                entry["status"] = st_code
                pt = int(entry.get("prompt_tokens") or 0)
                ct = int(entry.get("completion_tokens") or 0)
                self._total_prompt_tokens += pt
                self._total_completion_tokens += ct
                if st_code >= 400:
                    self._total_errors += 1
                    if st_code == 429:
                        self._total_429 += 1
                self._touch_ip_unlocked(
                    str(entry["ip"]),
                    active_delta=-1,
                    status=st_code,
                    prompt_t=pt,
                    comp_t=ct,
                )
            snap = {k: v for k, v in entry.items() if not k.startswith("_")}
        if snap is not None:
            self.broadcast("req_update", snap)
        return snap

    def record_instant_request(
        self,
        *,
        ip: str,
        raw_ip: str = "",
        client_id: str = "",
        method: str = "POST",
        path: str = "/v1/chat/completions",
        api_flavor: str = "openai",
        model: str = "",
        status: int = 429,
        state: str = "rejected",
        error: str = "",
        user_agent: str = "",
        duration_ms: float = 0.0,
    ) -> dict[str, Any]:
        snap = self.begin_request(
            ip=ip,
            raw_ip=raw_ip,
            client_id=client_id,
            method=method,
            path=path,
            api_flavor=api_flavor,
            model=model,
            user_agent=user_agent,
        )
        updated = self.update_request(
            snap["req_id"],
            status=status,
            state=state,
            error=error[:240],
            duration_ms=round(duration_ms, 1),
        )
        return updated or snap

    def list_logs(
        self,
        *,
        limit: int = 200,
        ip_filter: str | None = None,
        status_filter: str | None = None,
        api_filter: str | None = None,
    ) -> dict[str, Any]:
        lim = max(1, min(int(limit), self._max_logs))
        ip_q = (ip_filter or "").strip().lower()
        st_q = (status_filter or "").strip().lower()
        api_q = (api_filter or "").strip().lower()

        with self._lock:
            rows = []
            active_count = 0
            for e in reversed(self._logs):
                if not e.get("_finalized"):
                    active_count += 1
                if ip_q and ip_q not in str(e.get("ip", "")).lower() and ip_q not in str(e.get("client_id", "")).lower():
                    continue
                if api_q and str(e.get("api_flavor", "")).lower() != api_q:
                    continue
                if st_q:
                    if st_q == "active" and e.get("_finalized"):
                        continue
                    elif st_q == "ok" and int(e.get("status") or 0) != 200:
                        continue
                    elif st_q == "error" and int(e.get("status") or 0) < 400:
                        continue
                    elif st_q.isdigit() and int(e.get("status") or 0) != int(st_q):
                        continue
                if len(rows) < lim:
                    rows.append({k: v for k, v in e.items() if not k.startswith("_")})

            ip_summary = sorted(
                (dict(v) for v in self._ip_stats.values()),
                key=lambda x: (x["active"], x["last_ts"]),
                reverse=True,
            )[:32]

            stats = {
                "total_requests": self._total_requests,
                "active_requests": active_count,
                "total_errors": self._total_errors,
                "total_429": self._total_429,
                "unique_ips": len(self._ip_stats),
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_ple_odirect_mb": round(self._total_ple_odirect_mb, 3),
                "total_emb_odirect_mb": round(self._total_emb_odirect_mb, 3),
                "total_nvme_odirect_mb": round(
                    self._total_ple_odirect_mb + self._total_emb_odirect_mb + self._total_ssd_odirect_mb,
                    3,
                ),
                "total_ssd_odirect_mb": round(self._total_ssd_odirect_mb, 3),
                "total_evictions": self._total_evictions,
                "total_model_swaps": self._total_model_swaps,
            }
        return {"logs": rows, "ip_summary": ip_summary, "stats": stats}

    # ------------------------------------------------------------------
    # Live GPU optical spindle / hierarchy CD-swap events
    # ------------------------------------------------------------------
    def ensure_gpu_slots(self, gpu_ids: list[int], *, model: str = "", format_id: str = "", mode: str = "") -> None:
        with self._lock:
            for gid in gpu_ids:
                if gid not in self._gpu_slots:
                    self._gpu_slots[gid] = {
                        "gpu_id": int(gid),
                        "state": "idle",
                        "model": model,
                        "format": format_id,
                        "mode": mode,
                        "req_id": "",
                        "client_ip": "",
                        "pos": 0,
                        "max_seq": 0,
                        "token_id": 0,
                        "embd_sector_offset": 0,
                        "experts": [],
                        "drafter": "idle",
                        "n_draft": 0,
                        "n_acc": 0,
                        "ple_odirect_mb": 0.0,
                        "ple_delta_kb": 0.0,
                        "ple_rows": 0,
                        "ple_cache_hits": 0,
                        "ple_dedup_hits": 0,
                        "ssd_mb": 0.0,
                        "ssd_delta_kb": 0.0,
                        "evictions": 0,
                        "vram_hit_pct": 100.0,
                        "crc_ok": 0,
                        "kv_mb": 0.0,
                        "kv_slabs": 0,
                        "live_tok_s": 0.0,
                        "updated_at": _iso_now(),
                    }
                else:
                    if model:
                        self._gpu_slots[gid]["model"] = model
                    if format_id:
                        self._gpu_slots[gid]["format"] = format_id
                    if mode:
                        self._gpu_slots[gid]["mode"] = mode

    def record_engine_trace(
        self,
        gpu_id: int,
        trace: dict[str, Any],
        *,
        req_id: str = "",
        client_ip: str = "",
        model: str = "",
        format_id: str = "",
        mode: str = "",
        live_tok_s: float = 0.0,
    ) -> dict[str, Any]:
        gid = int(gpu_id)
        now_iso = _iso_now()
        phase = str(trace.get("phase") or "decode")
        tok_id = int(trace.get("token_id") or 0)
        emb_row_align = max(4096, int(trace.get("emb_row_align") or 4096))
        ple_mb = float(trace.get("ple_odirect_mb") or 0.0)
        emb_mb = float(trace.get("emb_odirect_mb") or 0.0)
        ssd_mb = float(trace.get("ssd_mb") or 0.0)
        evicts = int(trace.get("evictions") or 0)
        experts = [int(x) for x in (trace.get("experts") or [])][:8]
        eff_fmt = str(format_id or trace.get("format") or "")
        is_dense = str(trace.get("arch") or "").lower() == "dense" or eff_fmt in ("HQDN0001", "HQDN0002")

        with self._lock:
            prev = self._gpu_prev_counters.get(gid) or {
                "ple_mb": 0.0,
                "emb_mb": 0.0,
                "ssd_mb": 0.0,
                "evicts": 0.0,
                "req_id": "",
            }
            if prev.get("req_id") != req_id or ple_mb < float(prev["ple_mb"]) or emb_mb < float(prev.get("emb_mb", 0.0)):
                ple_delta_mb = ple_mb
                emb_delta_mb = emb_mb
                ssd_delta_mb = ssd_mb
                evict_delta = evicts
            else:
                ple_delta_mb = max(0.0, ple_mb - float(prev["ple_mb"]))
                emb_delta_mb = max(0.0, emb_mb - float(prev.get("emb_mb", 0.0)))
                ssd_delta_mb = max(0.0, ssd_mb - float(prev["ssd_mb"]))
                evict_delta = max(0, evicts - int(prev["evicts"]))
            self._gpu_prev_counters[gid] = {
                "ple_mb": ple_mb,
                "emb_mb": emb_mb,
                "ssd_mb": ssd_mb,
                "evicts": float(evicts),
                "req_id": req_id,
            }
            self._total_ple_odirect_mb += ple_delta_mb
            self._total_emb_odirect_mb += emb_delta_mb
            self._total_ssd_odirect_mb += ssd_delta_mb
            self._total_evictions += evict_delta

            slot = self._gpu_slots.get(gid)
            if slot is None:
                slot = {"gpu_id": gid}
                self._gpu_slots[gid] = slot
            prev_experts = [int(x) for x in (slot.get("experts") or [])]
            if experts:
                prev_set = set(prev_experts)
                cur_set = set(experts)
                experts_in = [e for e in experts if e not in prev_set]
                experts_kept = [e for e in experts if e in prev_set]
                experts_out = [e for e in prev_experts if e not in cur_set]
            else:
                experts_in, experts_kept, experts_out = [], [], []
            n_layers = int(trace.get("n_layers") or slot.get("n_layers") or 0)
            resident_layers = int(trace.get("resident_layers") or slot.get("resident_layers") or 0)
            streamed_layers = int(trace.get("streamed_layers") or 0)
            n_local_layers = int(trace.get("n_local_layers") or slot.get("n_local_layers") or 0)
            n_global_layers = int(trace.get("n_global_layers") or slot.get("n_global_layers") or 0)
            sliding_window = int(trace.get("sliding_window") or slot.get("sliding_window") or 0)
            swa_ring_pos = int(trace.get("swa_ring_pos") or 0)
            prefix_val = int(trace.get("prefix") or slot.get("prefix") or 0)
            arch_flags = int(trace.get("arch_flags") or slot.get("arch_flags") or 0)
            kv_swa_mb = round(float(trace.get("kv_swa_mb") or 0.0), 2)
            kv_global_mb = round(float(trace.get("kv_global_mb") or 0.0), 2)
            emb_reads = int(trace.get("emb_reads") or 0)

            slot.update(
                {
                    "gpu_id": gid,
                    "state": "prefill" if phase == "prefill" else "decoding",
                    "model": model or slot.get("model", ""),
                    "format": eff_fmt or slot.get("format", ""),
                    "mode": mode or slot.get("mode", ""),
                    "arch": "dense" if is_dense else "moe",
                    "req_id": req_id,
                    "client_ip": client_ip,
                    "pos": int(trace.get("pos") or 0),
                    "max_seq": int(trace.get("max_seq") or slot.get("max_seq") or 0),
                    "token_id": tok_id,
                    "emb_row_align": emb_row_align,
                    "embd_sector_offset": tok_id * emb_row_align,
                    "emb_odirect_mb": round(emb_mb, 4),
                    "emb_delta_kb": round(emb_delta_mb * 1000.0, 2),
                    "emb_reads": emb_reads,
                    "experts": experts,
                    "experts_in": experts_in,
                    "experts_out": experts_out,
                    "experts_kept": experts_kept,
                    "drafter": str(trace.get("drafter") or "base"),
                    "n_draft": int(trace.get("n_draft") or 0),
                    "n_acc": int(trace.get("n_acc") or 0),
                    "ple_odirect_mb": round(ple_mb, 4),
                    "ple_delta_kb": round(ple_delta_mb * 1000.0, 2),
                    "ple_rows": int(trace.get("ple_rows") or 0),
                    "ple_cache_hits": int(trace.get("ple_cache_hits") or 0),
                    "ple_dedup_hits": int(trace.get("ple_dedup_hits") or 0),
                    "ssd_mb": round(ssd_mb, 4),
                    "ssd_delta_kb": round(ssd_delta_mb * 1000.0, 2),
                    "evictions": evicts,
                    "evict_delta": evict_delta,
                    "vram_hit_pct": round(float(trace.get("vram_hit_pct", 100.0)), 2),
                    "crc_ok": int(trace.get("crc_ok") or 0),
                    "kv_mb": round(float(trace.get("kv_mb") or 0.0), 2),
                    "kv_swa_mb": kv_swa_mb,
                    "kv_global_mb": kv_global_mb,
                    "kv_slabs": int(trace.get("kv_slabs") or 0),
                    "swa_ring_pos": swa_ring_pos,
                    "n_layers": n_layers,
                    "resident_layers": resident_layers,
                    "streamed_layers": streamed_layers,
                    "n_local_layers": n_local_layers,
                    "n_global_layers": n_global_layers,
                    "sliding_window": sliding_window,
                    "prefix": prefix_val,
                    "arch_flags": arch_flags,
                    "live_tok_s": round(float(live_tok_s), 1),
                    "updated_at": now_iso,
                }
            )

            self._op_seq += 1
            if ssd_delta_mb > 0 or evict_delta > 0:
                op_kind = "ssd_swap"
            elif ple_delta_mb > 0:
                op_kind = "ple_stream"
            elif is_dense:
                op_kind = "dense_step"
            else:
                op_kind = "expert_activate"
            op = {
                "seq": self._op_seq,
                "ts": now_iso,
                "kind": op_kind,
                "arch": "dense" if is_dense else "moe",
                "format": slot["format"],
                "gpu_id": gid,
                "req_id": req_id,
                "client_ip": client_ip,
                "model": slot["model"],
                "phase": phase,
                "pos": slot["pos"],
                "token_id": tok_id,
                "emb_row_align": emb_row_align,
                "embd_sector_hex": f"0x{tok_id * emb_row_align:08x}",
                "emb_odirect_mb": slot["emb_odirect_mb"],
                "emb_delta_kb": slot["emb_delta_kb"],
                "emb_reads": emb_reads,
                "experts": experts,
                "experts_in": experts_in,
                "experts_out": experts_out,
                "experts_kept": experts_kept,
                "drafter": slot["drafter"],
                "n_draft": slot["n_draft"],
                "n_acc": slot["n_acc"],
                "ple_delta_kb": slot["ple_delta_kb"],
                "ple_rows": slot["ple_rows"],
                "ple_cache_hits": slot["ple_cache_hits"],
                "ple_dedup_hits": slot["ple_dedup_hits"],
                "ssd_delta_kb": slot["ssd_delta_kb"],
                "evict_delta": evict_delta,
                "vram_hit_pct": slot["vram_hit_pct"],
                "crc_ok": slot["crc_ok"],
                "kv_mb": slot["kv_mb"],
                "kv_swa_mb": kv_swa_mb,
                "kv_global_mb": kv_global_mb,
                "kv_slabs": slot["kv_slabs"],
                "swa_ring_pos": swa_ring_pos,
                "n_layers": n_layers,
                "resident_layers": resident_layers,
                "streamed_layers": streamed_layers,
                "n_local_layers": n_local_layers,
                "n_global_layers": n_global_layers,
                "sliding_window": sliding_window,
                "prefix": prefix_val,
                "arch_flags": arch_flags,
                "live_tok_s": slot["live_tok_s"],
            }
            self._disc_ops.append(op)
            slot_snap = dict(slot)

        self.broadcast("disc_op", {"op": op, "gpu_slot": slot_snap})
        return op

    def mark_gpu_idle(self, gpu_id: int, *, req_id: str = "", steady_tok_s: float = 0.0) -> None:
        gid = int(gpu_id)
        with self._lock:
            slot = self._gpu_slots.get(gid)
            if slot is None:
                return
            if req_id and slot.get("req_id") not in ("", req_id):
                return
            slot["state"] = "idle"
            slot["req_id"] = ""
            slot["client_ip"] = ""
            slot["drafter"] = "idle"
            if steady_tok_s > 0:
                slot["live_tok_s"] = round(float(steady_tok_s), 1)
            slot["updated_at"] = _iso_now()
            slot_snap = dict(slot)
        self.broadcast("gpu_idle", slot_snap)

    def record_model_swap(
        self,
        action: str,
        *,
        model_id: str,
        format_id: str = "",
        disk_gb: float = 0.0,
        vram_gb: float = 0.0,
        gpu_ids: list[int] | None = None,
        reason: str = "on_demand",
    ) -> dict[str, Any]:
        now_iso = _iso_now()
        with self._lock:
            self._op_seq += 1
            if action in ("model_mounted", "model_ejected"):
                self._total_model_swaps += 1
            if action == "model_ejected":
                for gid in (gpu_ids or list(self._gpu_slots.keys())):
                    if gid in self._gpu_slots and self._gpu_slots[gid].get("model") == model_id:
                        self._gpu_slots[gid]["state"] = "ejected"
                        self._gpu_slots[gid]["model"] = ""
                        self._gpu_slots[gid]["experts"] = []
            op = {
                "seq": self._op_seq,
                "ts": now_iso,
                "kind": action,
                "model": model_id,
                "format": format_id,
                "disk_gb": round(float(disk_gb), 3),
                "vram_gb": round(float(vram_gb), 3),
                "gpu_ids": list(gpu_ids or []),
                "reason": reason,
            }
            self._disc_ops.append(op)
        self.broadcast("model_swap", op)
        return op

    def hierarchy_snapshot(self) -> dict[str, Any]:
        with self._lock:
            gpus = [dict(self._gpu_slots[k]) for k in sorted(self._gpu_slots)]
            ops = list(reversed(self._disc_ops))[:80]
        return {"gpu_slots": gpus, "recent_ops": ops}
