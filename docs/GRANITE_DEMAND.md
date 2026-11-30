# Granite 3.1: full MoE control, not a Mixtral extrapolation

Publisher: [IBM Granite-3.1-1B-A400M-Base](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base/tree/408b6e90baab8cf24f4aa9f8e19703ffa0a53b29);
Apache 2.0, transformers built-in `GraniteMoeForCausalLM`, no remote code.
Approved scope: two BF16 safetensors shards and seven associated files;
no new Mixtral weights. All publisher IDs are in `harpq.publication_assets`.
Shard SHA-256s: `6933b6375074dc6cc4c0b98c9e126cd5fc899ef0cd80db0a932a232c6393c9cd`
and `271870f88e36f28ca87e86e11fa971b0b3e268fb9ac4495d42c66fdd1bc9d060`.
WSL directory: `/home/ps-a/harpq-wsl-preflight.LPsJWC/full-moe-granite.tlr6Nm`.
Acquisition receipt: `7f0f16b47e926065d9d243a69f38298927f98efa73d3c01d72a3d36fdb105c09`.

## Gate before progressively quantizing experts

Run the complete 24-block model, including embedding, attention, per-layer
router, top-eight mixture out of 32, final norm and vocabulary head. Two
predeclared prompts, four free-running greedy tokens each, including all
prompt positions, KV retained on GPU. Dense BF16 is a numerical control.
The second arm creates an empty model, installs a reader instead of all
48 expert matrices, then loads only shared parameters. For each input and
output projection read just the selected experts' contiguous publisher
byte ranges. Verify each slice against a digest table built independently
at acquisition, before H2D. Require exact top-eight sets, generated IDs and
all logits vs the separate original arm. Do not infer SSD speed, NAND
traffic or HARP-Q quantized quality from this buffered BF16 read path.

## RTX 4090 result, 2026-11-30

218 tensors and 2,669,250,560 payload bytes reconciled to the publisher
index. Separate network-isolated WSL2 workers, 6 GiB host/no swap,
torch 2.7.1+cu126, driver 610.88. Fourteen one-token forwards per arm:
all 14 × 49,152 logits were **bit-identical**, including eight generated
tokens across two prompts. All 336 router sets agreed. All 5,376 expert
file offsets/lengths were exactly those requested by these routers.
Offline admission scanned the original files once; each inference step
then requested 576 MiB of BF16 experts. Scanning all 32 would be
2,304 MiB (counterfactual, not measured physical SSD savings).

Persistent parameters: 1,334,625,280 dense vs 126,665,728 shared-only.
Peak PyTorch GPU allocation: 2,703,741,952 vs 291,861,504 bytes (2.52 vs
0.27 GiB), not total device memory. No latency or quantized-quality claim.
Mac and WSL independently produced audit
`29488bb71d999ea8dd8e3ec3a727d1b1715fe7d1444f0b0a885fb4135a9459a4`.
Catalog: `95ee14710c3312e3a14d47b6212bd242404340e108bdcac3f0f63a54165bab8e`.
`audit_granite_control.py ROOT INDEX_PIN ORIGINAL_PIN DEMAND_PIN` replays
without weights. Next: one expert's two matrices at progressive depths
vs dense quantized reference, then full-model replacement and budget study.

Follow-up: the [full Granite progressive study](GRANITE_PROGRESSIVE.md)
measured W4/W6 reads, reference parity and held-out PPL, then screened
two residual/scale designs away from the test split. A correct stream
did not imply near-BF16 quality.
