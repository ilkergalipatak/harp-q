#!/usr/bin/env python3
"""Zero-dependency Ollama REST API client (`/api/tags`, `/api/chat` NDJSON streaming) for `harpq serve`."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream an Ollama `/api/chat` response from `harpq serve`")
    parser.add_argument(
        "--host",
        default="http://127.0.0.1:11434",
        help="HARP-Q server URL (use `harpq serve <pack> --api-preset ollama` for port 11434)",
    )
    parser.add_argument("--prompt", default="Explain progressive quantization in two concise sentences.")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--api-key", default="", help="Optional Bearer token if server was started with --api-key")
    args = parser.parse_args()

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    tags_req = urllib.request.Request(f"{args.host}/api/tags", headers=headers, method="GET")
    with urllib.request.urlopen(tags_req, timeout=10) as r:
        models = json.loads(r.read().decode("utf-8")).get("models", [])
    model_name = models[0]["name"] if models else "default"

    payload = json.dumps(
        {
            "model": model_name,
            "messages": [{"role": "user", "content": args.prompt}],
            "stream": True,
            "options": {"num_predict": args.max_tokens},
        }
    ).encode("utf-8")
    chat_req = urllib.request.Request(f"{args.host}/api/chat", data=payload, headers=headers, method="POST")

    final_ev = None
    with urllib.request.urlopen(chat_req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            ev = json.loads(line)
            if "error" in ev:
                raise RuntimeError(f"Server error: {ev['error']}")
            msg = ev.get("message") or {}
            delta = msg.get("content", "")
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
            if ev.get("done"):
                final_ev = ev
                break
    print()
    if final_ev:
        metrics = final_ev.get("harpq_metrics") or {}
        print(
            f"[{model_name}] {metrics.get('steady_tok_s', 0.0):.2f} tok/s | "
            f"prompt={final_ev.get('prompt_eval_count', 0)} gen={final_ev.get('eval_count', 0)} | "
            f"VRAM {metrics.get('gpu_vram_used_gb', 0.0):.2f} GB | Host RAM {metrics.get('host_peak_rss_gb', 0.0):.3f} GB",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
