"""Self-contained GGUF-to-HARP-Q model packers packaged directly inside ``harpq``."""

from __future__ import annotations

PACKER_MODULES: dict[str, str] = {
    "HQMOE001": "harpq.packers.qwen3_moe",
    "HQGOE001": "harpq.packers.gptoss_moe",
    "HQGLM001": "harpq.packers.glm5_moe",
    "HQMTP001": "harpq.packers.glm5_mtp",
    "HQQW4001": "harpq.packers.qwen4_moe",
    "HQDN0001": "harpq.packers.dense_llama",
    "HQDN0002": "harpq.packers.dense_neuron",
}

__all__ = ["PACKER_MODULES"]
