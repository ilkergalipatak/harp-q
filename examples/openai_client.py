#!/usr/bin/env python3
"""Zero-dependency OpenAI SSE streaming client for a running `harpq serve` instance."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream a chat completion from `harpq serve`")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="HARP-Q server base URL")
    parser.add_argument("--prompt", default="What is the capital of France? Answer in one short sentence.")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    with urllib.request.urlopen(f"{args.base_url}/v1/models", timeout=10) as r:
        model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]

    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{args.base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    metrics = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(f"Server error: {obj['error']}")
            if "harpq_metrics" in obj:
                metrics = obj["harpq_metrics"]
            delta = obj["choices"][0].get("delta", {}).get("content", "")
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
    print()
    if metrics:
        print(
            f"[{model_id}] {metrics['steady_tok_s']:.2f} tok/s | TTFT {metrics['ttft_ms']:.1f} ms | "
            f"VRAM {metrics['gpu_vram_used_gb']:.2f} GB | Host RAM {metrics['host_peak_rss_gb']:.3f} GB",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
