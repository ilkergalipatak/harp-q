"""Zero-dependency concurrency scheduler, backpressure controller, and async job manager for HARP-Q.

Provides production multi-user calibration on top of both single-GPU ``NativeEngineSession``
and multi-GPU ``MultiGpuReplicaSession`` with zero third-party dependencies:
  - Bounded wait queue with fast ``429 Too Many Requests`` + ``Retry-After`` backpressure
  - Configurable wait timeout returning ``503 Service Unavailable`` instead of hanging clients
  - Pluggable queueing policies: ``fifo``, ``sjf`` (shortest-job-first with anti-starvation aging),
    and ``fair`` (per-client round-robin fairness)
  - Per-client concurrency caps (``max_per_client``) and ``max_tokens_cap`` GPU-hog protection
  - Hot-recalibration via ``update_config(...)`` without reloading GPU weights
  - Non-blocking asynchronous inference jobs (``202 Accepted`` -> poll / cancel / optional webhook)
"""

from __future__ import annotations

import ipaddress
import json
import socket
import threading
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator


VALID_QUEUE_POLICIES = ("fifo", "sjf", "fair")


class SchedulerError(RuntimeError):
    """Base class for scheduler admission/wait errors mapped cleanly to HTTP status codes."""

    http_status: int = 503
    error_type: str = "server_error"
    retry_after_s: int = 1

    def __init__(self, message: str, *, retry_after_s: int = 1) -> None:
        super().__init__(message)
        self.retry_after_s = max(1, int(retry_after_s))


class QueueFullError(SchedulerError):
    http_status = 429
    error_type = "rate_limit_error"


class ClientLimitError(SchedulerError):
    http_status = 429
    error_type = "rate_limit_error"


class QueueTimeoutError(SchedulerError):
    http_status = 503
    error_type = "server_overloaded_error"


class RequestCanceledError(SchedulerError):
    http_status = 499
    error_type = "request_canceled"


@dataclass
class SchedulerConfig:
    """Calibratable multi-user serving parameters."""

    max_concurrent: int = 1
    max_queue_size: int = 32
    queue_timeout_s: float = 60.0
    queue_policy: str = "fifo"  # fifo | sjf | fair
    max_per_client: int = 0  # 0 = unlimited
    max_tokens_cap: int = 0  # 0 = unlimited
    async_max_jobs: int = 256
    async_job_ttl_s: float = 3600.0
    allow_webhooks: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {self.max_concurrent}")
        if self.max_queue_size < 0:
            raise ValueError(f"max_queue_size must be >= 0, got {self.max_queue_size}")
        if self.queue_timeout_s <= 0:
            raise ValueError(f"queue_timeout_s must be > 0, got {self.queue_timeout_s}")
        policy = (self.queue_policy or "fifo").strip().lower()
        if policy not in VALID_QUEUE_POLICIES:
            raise ValueError(f"queue_policy must be one of {VALID_QUEUE_POLICIES}, got {self.queue_policy!r}")
        self.queue_policy = policy
        if self.max_per_client < 0:
            raise ValueError(f"max_per_client must be >= 0, got {self.max_per_client}")
        if self.max_tokens_cap < 0:
            raise ValueError(f"max_tokens_cap must be >= 0, got {self.max_tokens_cap}")
        if self.async_max_jobs < 1:
            raise ValueError(f"async_max_jobs must be >= 1, got {self.async_max_jobs}")
        if self.async_job_ttl_s <= 0:
            raise ValueError(f"async_job_ttl_s must be > 0, got {self.async_job_ttl_s}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_concurrent": self.max_concurrent,
            "max_queue_size": self.max_queue_size,
            "queue_timeout_s": round(self.queue_timeout_s, 3),
            "queue_policy": self.queue_policy,
            "max_per_client": self.max_per_client,
            "max_tokens_cap": self.max_tokens_cap,
            "async_max_jobs": self.async_max_jobs,
            "async_job_ttl_s": round(self.async_job_ttl_s, 1),
            "allow_webhooks": self.allow_webhooks,
        }


@dataclass
class _Waiter:
    seq: int
    client_id: str
    est_cost: int
    priority: int
    enqueued_at: float
    cancel_event: threading.Event | None = None
    granted: bool = False
    canceled: bool = False


class ExecutionLease:
    """Context manager holding one active execution slot inside ``RequestScheduler``."""

    def __init__(self, scheduler: "RequestScheduler", client_id: str, queue_wait_ms: float) -> None:
        self._scheduler = scheduler
        self.client_id = client_id
        self.queue_wait_ms = queue_wait_ms
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._scheduler._release(self.client_id)

    def __enter__(self) -> "ExecutionLease":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class RequestScheduler:
    """Thread-safe admission, priority/fairness queueing, and live recalibration controller."""

    def __init__(self, config: SchedulerConfig | None = None, *, max_hw_concurrent: int | None = None) -> None:
        self._cfg = config if config is not None else SchedulerConfig()
        self._max_hw_concurrent = max(
            self._cfg.max_concurrent,
            int(max_hw_concurrent) if max_hw_concurrent is not None else self._cfg.max_concurrent,
        )
        self._cond = threading.Condition()
        self._in_flight = 0
        self._waiters: list[_Waiter] = []
        self._seq = 0
        self._client_total: dict[str, int] = {}  # in_flight + queued per client
        self._client_in_flight: dict[str, int] = {}
        self._client_served_seq: dict[str, int] = {}

        # Metrics
        self._admitted_total = 0
        self._completed_total = 0
        self._rejected_queue_full = 0
        self._rejected_client_limit = 0
        self._timed_out_total = 0
        self._canceled_queued_total = 0
        self._wait_ms_sum = 0.0
        self._wait_ms_max = 0.0
        self._last_wait_ms = 0.0

    @property
    def config(self) -> SchedulerConfig:
        with self._cond:
            return SchedulerConfig(**self._cfg.to_dict())

    def clamp_max_tokens(self, requested: int) -> int:
        with self._cond:
            cap = self._cfg.max_tokens_cap
        if cap > 0 and requested > cap:
            return cap
        return requested

    def set_hw_concurrency(self, hw_concurrent: int, *, auto_match: bool = False) -> None:
        """Update hardware concurrency ceiling after a dynamic model load/hot-swap."""
        hw = max(1, int(hw_concurrent))
        with self._cond:
            self._max_hw_concurrent = hw
            cur = self._cfg.to_dict()
            if auto_match or cur["max_concurrent"] > hw:
                cur["max_concurrent"] = hw
                self._cfg = SchedulerConfig(**cur)
            self._dispatch_next_unlocked(time.monotonic())

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Hot-update calibration knobs at runtime without restarting the GPU engine."""
        allowed = {
            "max_concurrent",
            "max_queue_size",
            "queue_timeout_s",
            "queue_policy",
            "max_per_client",
            "max_tokens_cap",
            "async_max_jobs",
            "async_job_ttl_s",
        }
        unknown = set(updates.keys()) - allowed
        if unknown:
            raise ValueError(f"Unsupported calibration field(s): {sorted(unknown)}; allowed: {sorted(allowed)}")

        with self._cond:
            cur = self._cfg.to_dict()
            for k, v in updates.items():
                if k in ("max_concurrent", "max_queue_size", "max_per_client", "max_tokens_cap", "async_max_jobs"):
                    if isinstance(v, bool):
                        raise ValueError(f"Field '{k}' must be an integer, not bool")
                    cur[k] = int(v)
                elif k in ("queue_timeout_s", "async_job_ttl_s"):
                    if isinstance(v, bool):
                        raise ValueError(f"Field '{k}' must be a number, not bool")
                    cur[k] = float(v)
                elif k == "queue_policy":
                    cur[k] = str(v).strip().lower()
            if cur["max_concurrent"] > self._max_hw_concurrent:
                raise ValueError(
                    f"max_concurrent ({cur['max_concurrent']}) cannot exceed active GPU worker concurrency "
                    f"({self._max_hw_concurrent})"
                )
            new_cfg = SchedulerConfig(**cur)
            self._cfg = new_cfg
            self._dispatch_next_unlocked(time.monotonic())
            return self._cfg.to_dict()

    def _waiter_rank(self, w: _Waiter, now: float) -> tuple[Any, ...]:
        # Higher numeric priority always goes first; tie-break depends on queue_policy.
        prio = -w.priority
        pol = self._cfg.queue_policy
        if pol == "sjf":
            # Anti-starvation aging: every 10s spent waiting reduces effective cost by 1,000 tokens
            waited_s = max(0.0, now - w.enqueued_at)
            aged_cost = max(0.0, float(w.est_cost) - waited_s * 100.0)
            return (prio, aged_cost, w.seq)
        if pol == "fair":
            # Prefer clients with fewer currently running requests, then least-recently-served
            active_c = self._client_in_flight.get(w.client_id, 0)
            last_srv = self._client_served_seq.get(w.client_id, 0)
            return (prio, active_c, last_srv, w.seq)
        return (prio, w.seq)

    def _dispatch_next_unlocked(self, now: float) -> None:
        while self._in_flight < self._cfg.max_concurrent and self._waiters:
            # Drop any waiter whose cancel_event already fired before dispatching
            live_waiters = []
            for w in self._waiters:
                if w.cancel_event is not None and w.cancel_event.is_set():
                    w.canceled = True
                else:
                    live_waiters.append(w)
            self._waiters = live_waiters
            if not self._waiters:
                break
            best = min(self._waiters, key=lambda w: self._waiter_rank(w, now))
            self._waiters.remove(best)
            best.granted = True
            self._in_flight += 1
            self._client_in_flight[best.client_id] = self._client_in_flight.get(best.client_id, 0) + 1
            self._admitted_total += 1
            self._client_served_seq[best.client_id] = self._admitted_total
        self._cond.notify_all()

    def wake_waiters(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def acquire(
        self,
        *,
        client_id: str = "anonymous",
        est_cost: int = 256,
        priority: int = 0,
        timeout_s: float | None = None,
        cancel_event: threading.Event | None = None,
        on_admitted_or_queued: Callable[[], None] | None = None,
    ) -> ExecutionLease:
        """Acquire one GPU execution slot, respecting concurrency, queue cap, fairness, and timeout."""
        cid = (client_id or "anonymous").strip() or "anonymous"
        t0 = time.monotonic()

        with self._cond:
            if cancel_event is not None and cancel_event.is_set():
                raise RequestCanceledError("Request canceled before admission.")

            # 1. Per-client simultaneous cap (in_flight + queued)
            c_cur = self._client_total.get(cid, 0)
            if self._cfg.max_per_client > 0 and c_cur >= self._cfg.max_per_client:
                self._rejected_client_limit += 1
                raise ClientLimitError(
                    f"Client concurrency limit reached ({c_cur}/{self._cfg.max_per_client} active/queued requests).",
                    retry_after_s=2,
                )

            # 2. Fast path: free GPU slot & no waiting higher-priority queue
            if self._in_flight < self._cfg.max_concurrent and not self._waiters:
                self._in_flight += 1
                self._client_total[cid] = c_cur + 1
                self._client_in_flight[cid] = self._client_in_flight.get(cid, 0) + 1
                self._admitted_total += 1
                self._client_served_seq[cid] = self._admitted_total
                self._last_wait_ms = 0.0
                if on_admitted_or_queued is not None:
                    on_admitted_or_queued()
                return ExecutionLease(self, cid, 0.0)

            # 3. Queue admission check (429 backpressure)
            if len(self._waiters) >= self._cfg.max_queue_size:
                self._rejected_queue_full += 1
                est_retry = max(1, min(30, int(len(self._waiters) / max(1, self._cfg.max_concurrent)) + 1))
                raise QueueFullError(
                    f"Server busy: request queue full ({len(self._waiters)}/{self._cfg.max_queue_size} waiting, "
                    f"{self._in_flight}/{self._cfg.max_concurrent} running).",
                    retry_after_s=est_retry,
                )

            # 4. Enqueue waiter
            self._seq += 1
            waiter = _Waiter(
                seq=self._seq,
                client_id=cid,
                est_cost=max(1, int(est_cost)),
                priority=int(priority),
                enqueued_at=t0,
                cancel_event=cancel_event,
            )
            self._waiters.append(waiter)
            self._client_total[cid] = c_cur + 1
            if on_admitted_or_queued is not None:
                on_admitted_or_queued()
            eff_timeout = self._cfg.queue_timeout_s if timeout_s is None else float(timeout_s)
            deadline = t0 + eff_timeout

            while not waiter.granted:
                if waiter.canceled or (cancel_event is not None and cancel_event.is_set()):
                    if waiter in self._waiters:
                        self._waiters.remove(waiter)
                    self._dec_client_total_unlocked(cid)
                    self._canceled_queued_total += 1
                    raise RequestCanceledError("Request canceled while waiting in queue.")

                now = time.monotonic()
                rem = deadline - now
                if rem <= 0.0:
                    if waiter in self._waiters:
                        self._waiters.remove(waiter)
                    self._dec_client_total_unlocked(cid)
                    self._timed_out_total += 1
                    raise QueueTimeoutError(
                        f"Timed out after waiting {now - t0:.1f}s in request queue "
                        f"({self._in_flight}/{self._cfg.max_concurrent} slots busy).",
                        retry_after_s=3,
                    )
                # Poll at most every 0.25s when cancel_event is present so cancellation is crisp
                wait_slice = min(rem, 0.25) if cancel_event is not None else rem
                self._cond.wait(timeout=wait_slice)

            wait_ms = (time.monotonic() - t0) * 1000.0
            self._wait_ms_sum += wait_ms
            if wait_ms > self._wait_ms_max:
                self._wait_ms_max = wait_ms
            self._last_wait_ms = wait_ms
            return ExecutionLease(self, cid, wait_ms)

    def _dec_client_total_unlocked(self, cid: str) -> None:
        rem = self._client_total.get(cid, 0) - 1
        if rem <= 0:
            self._client_total.pop(cid, None)
        else:
            self._client_total[cid] = rem

    def _release(self, client_id: str) -> None:
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            self._completed_total += 1
            rem_if = self._client_in_flight.get(client_id, 0) - 1
            if rem_if <= 0:
                self._client_in_flight.pop(client_id, None)
            else:
                self._client_in_flight[client_id] = rem_if
            self._dec_client_total_unlocked(client_id)
            self._dispatch_next_unlocked(time.monotonic())

    def telemetry(self) -> dict[str, Any]:
        with self._cond:
            avg_wait = (self._wait_ms_sum / self._admitted_total) if self._admitted_total > 0 else 0.0
            return {
                **self._cfg.to_dict(),
                "in_flight": self._in_flight,
                "queued": len(self._waiters),
                "active_clients": len(self._client_total),
                "admitted_total": self._admitted_total,
                "completed_total": self._completed_total,
                "rejected_queue_full_total": self._rejected_queue_full,
                "rejected_client_limit_total": self._rejected_client_limit,
                "timed_out_total": self._timed_out_total,
                "canceled_queued_total": self._canceled_queued_total,
                "avg_queue_wait_ms": round(avg_wait, 2),
                "max_queue_wait_ms": round(self._wait_ms_max, 2),
                "last_queue_wait_ms": round(self._last_wait_ms, 2),
            }


def _validate_webhook_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("webhook_url must be a valid http:// or https:// URL")
    host = parsed.hostname or ""
    if not host:
        raise ValueError("webhook_url missing hostname")
    # Basic SSRF guard: block loopback/link-local/metadata IPs
    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_unspecified:
                raise ValueError(f"webhook_url resolves to restricted address {ip}")
    except socket.gaierror:
        pass
    return parsed.geturl()


@dataclass
class AsyncJobRecord:
    job_id: str
    kind: str  # chat_completion | completion
    model: str
    client_id: str
    priority: int
    created_at: float
    status: str = "queued"  # queued | running | completed | failed | canceled
    started_at: float | None = None
    finished_at: float | None = None
    queue_wait_ms: float = 0.0
    generated_tokens: int = 0
    partial_text: str = ""
    chunks: list[str] = field(default_factory=list, repr=False)
    response: dict[str, Any] | None = None
    error: str | None = None
    webhook_url: str | None = None
    webhook_delivered: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self, *, include_partial: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.job_id,
            "object": "harpq.async_job",
            "kind": self.kind,
            "model": self.model,
            "status": self.status,
            "priority": self.priority,
            "created_at": int(self.created_at),
            "started_at": int(self.started_at) if self.started_at is not None else None,
            "finished_at": int(self.finished_at) if self.finished_at is not None else None,
            "queue_wait_ms": round(self.queue_wait_ms, 2),
            "generated_tokens": self.generated_tokens,
            "poll_url": f"/v1/async/jobs/{self.job_id}",
            "stream_url": f"/v1/async/jobs/{self.job_id}/stream",
            "cancel_url": f"/v1/async/jobs/{self.job_id}",
        }
        if self.metadata:
            out["metadata"] = self.metadata
        if include_partial and self.status == "running" and self.partial_text:
            out["partial_text"] = self.partial_text
        if self.response is not None:
            out["response"] = self.response
        if self.error is not None:
            out["error"] = self.error
        if self.webhook_url is not None:
            out["webhook_delivered"] = self.webhook_delivered
        return out


class AsyncJobManager:
    """Manages non-blocking asynchronous inference jobs backed by ``RequestScheduler``."""

    def __init__(self, scheduler: RequestScheduler) -> None:
        self._scheduler = scheduler
        self._cond = threading.Condition()
        self._lock = self._cond
        self._jobs: dict[str, AsyncJobRecord] = {}
        self._order: list[str] = []

    def _prune_unlocked(self, now: float) -> None:
        cfg = self._scheduler.config
        keep: list[str] = []
        for jid in self._order:
            rec = self._jobs.get(jid)
            if rec is None:
                continue
            if rec.finished_at is not None and (now - rec.finished_at) > cfg.async_job_ttl_s:
                self._jobs.pop(jid, None)
                continue
            keep.append(jid)
        # Evict oldest finished jobs if above async_max_jobs
        while len(keep) >= cfg.async_max_jobs:
            evicted = False
            for idx, jid in enumerate(keep):
                rec = self._jobs.get(jid)
                if rec is not None and rec.status in ("completed", "failed", "canceled"):
                    keep.pop(idx)
                    self._jobs.pop(jid, None)
                    evicted = True
                    break
            if not evicted:
                break
        self._order = keep

    def submit(
        self,
        *,
        kind: str,
        model: str,
        client_id: str,
        est_cost: int,
        priority: int,
        webhook_url: str | None,
        metadata: dict[str, Any] | None,
        runner: Callable[[AsyncJobRecord, ExecutionLease], dict[str, Any]],
    ) -> AsyncJobRecord:
        cfg = self._scheduler.config
        clean_webhook: str | None = None
        if webhook_url:
            if not cfg.allow_webhooks:
                raise ValueError("webhook_url is disabled on this server (start with --allow-webhooks to enable)")
            clean_webhook = _validate_webhook_url(webhook_url)

        now = time.time()
        with self._lock:
            self._prune_unlocked(now)
            if len(self._jobs) >= cfg.async_max_jobs:
                raise QueueFullError(
                    f"Async job table full ({len(self._jobs)}/{cfg.async_max_jobs} active jobs).",
                    retry_after_s=5,
                )
            job_id = f"job-{uuid.uuid4().hex[:14]}"
            rec = AsyncJobRecord(
                job_id=job_id,
                kind=kind,
                model=model,
                client_id=client_id,
                priority=priority,
                created_at=now,
                webhook_url=clean_webhook,
                metadata=dict(metadata) if isinstance(metadata, dict) else {},
            )
            self._jobs[job_id] = rec
            self._order.append(job_id)

        admission_done = threading.Event()
        admission_error: list[BaseException | None] = [None]

        def _worker() -> None:
            try:
                with self._scheduler.acquire(
                    client_id=client_id,
                    est_cost=est_cost,
                    priority=priority,
                    cancel_event=rec.cancel_event,
                    on_admitted_or_queued=admission_done.set,
                ) as lease:
                    if rec.cancel_event.is_set():
                        with self._cond:
                            rec.status = "canceled"
                            rec.finished_at = time.time()
                            self._cond.notify_all()
                        return
                    with self._cond:
                        rec.status = "running"
                        rec.started_at = time.time()
                        rec.queue_wait_ms = lease.queue_wait_ms
                        self._cond.notify_all()
                    resp = runner(rec, lease)
                    with self._cond:
                        if rec.cancel_event.is_set():
                            rec.status = "canceled"
                            rec.finished_at = time.time()
                        else:
                            rec.status = "completed"
                            rec.response = resp
                            rec.finished_at = time.time()
                        self._cond.notify_all()
            except (QueueFullError, ClientLimitError) as exc:
                admission_error[0] = exc
                admission_done.set()
                with self._cond:
                    self._jobs.pop(job_id, None)
                    if job_id in self._order:
                        self._order.remove(job_id)
                    self._cond.notify_all()
                return
            except RequestCanceledError:
                admission_done.set()
                with self._cond:
                    rec.status = "canceled"
                    rec.finished_at = time.time()
                    self._cond.notify_all()
            except Exception as exc:
                admission_done.set()
                with self._cond:
                    rec.status = "failed"
                    rec.error = str(exc)
                    rec.finished_at = time.time()
                    self._cond.notify_all()
            finally:
                if rec.webhook_url and admission_error[0] is None:
                    self._deliver_webhook(rec)

        thr = threading.Thread(target=_worker, name=f"harpq-async-{job_id}", daemon=True)
        thr.start()
        admission_done.wait(timeout=2.0)
        if admission_error[0] is not None:
            raise admission_error[0]
        return rec

    def record_progress(self, rec: AsyncJobRecord, delta_text: str, delta_tokens: int = 1) -> None:
        with self._cond:
            if delta_text:
                rec.partial_text += delta_text
                rec.chunks.append(delta_text)
            if delta_tokens > 0:
                rec.generated_tokens += delta_tokens
            self._cond.notify_all()

    def iter_stream(self, job_id: str, *, from_index: int = 0) -> Iterator[dict[str, Any]] | None:
        """Return a live event iterator for an async job (replays missed chunks then tails live)."""
        with self._cond:
            self._prune_unlocked(time.time())
            if job_id not in self._jobs:
                return None

        def _gen() -> Iterator[dict[str, Any]]:
            idx = max(0, int(from_index))
            last_status: str | None = None
            while True:
                pending: list[tuple[int, str]] = []
                status_snap: dict[str, Any] | None = None
                terminal_snap: dict[str, Any] | None = None
                keepalive = False
                with self._cond:
                    rec = self._jobs.get(job_id)
                    if rec is None:
                        return
                    if rec.status != last_status:
                        last_status = rec.status
                        status_snap = rec.to_dict(include_partial=False)
                    if idx < len(rec.chunks):
                        for i in range(idx, len(rec.chunks)):
                            pending.append((i, rec.chunks[i]))
                        idx = len(rec.chunks)
                    if rec.status in ("completed", "failed", "canceled"):
                        terminal_snap = rec.to_dict(include_partial=False)
                    elif not pending and status_snap is None:
                        notified = self._cond.wait(timeout=15.0)
                        if not notified:
                            keepalive = True

                if status_snap is not None and terminal_snap is None:
                    yield {"event": "status", "data": status_snap}
                for c_idx, chunk in pending:
                    yield {"event": "delta", "data": {"id": job_id, "index": c_idx, "delta": chunk}}
                if terminal_snap is not None:
                    yield {"event": "done", "data": terminal_snap}
                    return
                if keepalive:
                    yield {"event": "keepalive", "data": None}

        return _gen()

    def get_snapshot(self, job_id: str, *, include_partial: bool = True) -> dict[str, Any] | None:
        with self._lock:
            self._prune_unlocked(time.time())
            rec = self._jobs.get(job_id)
            return rec.to_dict(include_partial=include_partial) if rec is not None else None

    def _deliver_webhook(self, rec: AsyncJobRecord) -> None:
        assert rec.webhook_url is not None
        payload = json.dumps(rec.to_dict(include_partial=False), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            rec.webhook_url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "harpq-async-webhook/0.1"},
            method="POST",
        )
        ok = False
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                ok = 200 <= resp.status < 300
        except Exception:
            ok = False
        with self._lock:
            rec.webhook_delivered = ok

    def get(self, job_id: str) -> AsyncJobRecord | None:
        with self._lock:
            self._prune_unlocked(time.time())
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_unlocked(time.time())
            ids = list(reversed(self._order))[: max(1, limit)]
            return [self._jobs[jid].to_dict(include_partial=False) for jid in ids if jid in self._jobs]

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._cond:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            if rec.status in ("queued", "running"):
                rec.cancel_event.set()
                if rec.status == "queued":
                    rec.status = "canceled"
                    rec.finished_at = time.time()
            self._cond.notify_all()
            snap = rec.to_dict(include_partial=False)
        self._scheduler.wake_waiters()
        return snap

    def summary(self) -> dict[str, int]:
        with self._lock:
            self._prune_unlocked(time.time())
            counts = {"total": 0, "queued": 0, "running": 0, "completed": 0, "failed": 0, "canceled": 0}
            for rec in self._jobs.values():
                counts["total"] += 1
                if rec.status in counts:
                    counts[rec.status] += 1
            return counts
