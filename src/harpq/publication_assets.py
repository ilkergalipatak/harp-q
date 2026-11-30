"""Allow-listed, pinned objects only; authorizations do not imply a repo snapshot."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from .marian_assets import verify_asset

GRANITE = ("ibm-granite/granite-3.1-1b-a400m-base", "408b6e90baab8cf24f4aa9f8e19703ffa0a53b29", {
    "README.md": (20783,"76771cc18d644ec96ddd1ce0f9280226888d4028"),
    "config.json": (891,"745881f0ef9ec8ff8d969a410ab25671854c8a41"),
    "generation_config.json": (132,"a31b06097b4da2a0fca6ff8a766782b35cddf076"),
    "model-00001-of-00002.safetensors": (1993497352,"6933b6375074dc6cc4c0b98c9e126cd5fc899ef0cd80db0a932a232c6393c9cd"),
    "model-00002-of-00002.safetensors": (675779512,"271870f88e36f28ca87e86e11fa971b0b3e268fb9ac4495d42c66fdd1bc9d060"),
    "model.safetensors.index.json": (19171,"4ec400ca9c6f8f9e65d6d748a28a7414f0328096"),
    "special_tokens_map.json": (1020,"7dec8d5885c2e56764c4416d6fa4e1baa024b139"),
    "tokenizer.json": (2057451,"4aa94164a898c41c89c347f753c08a82b52e620f"),
    "tokenizer_config.json": (4126,"e72c686d55d39777040cda554da071a1df3c3f38"),
})
WMT = ("datasets/google/wmt24pp", "fd7405c06494bc66a57b25f55d217a72f96e60dc", {
    "en-de_DE.jsonl": (844048,"c9364c8e1e089e848b674b9990c0c7ec903e4847"),
})


def fetch_pinned(root, spec):
    repo, revision, files = spec
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or any(p.name not in files for p in root.iterdir()):
        raise ValueError("not an asset directory")
    result = {}
    for name, (size, pin) in files.items():
        dst = root/name
        if not dst.exists():
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true"
            with NamedTemporaryFile(dir=root,delete=False) as f:
                tmp = Path(f.name)
                try:
                    with urlopen(url,timeout=90) as response:
                        if not response.geturl().startswith("https://"):
                            raise RuntimeError("insecure redirect")
                        left = size
                        while left:
                            block = response.read(min(left,1<<20))
                            if not block:
                                raise RuntimeError("short object")
                            f.write(block)
                            left -= len(block)
                        if response.read(1):
                            raise RuntimeError("overlong object")
                    f.flush()
                    verify_asset(tmp,size,pin)
                    dst.hardlink_to(tmp)
                finally:
                    tmp.unlink(missing_ok=True)
        result[name] = verify_asset(dst,size,pin)
        print("verified", name, size, flush=True)
    return dict(repo=repo, revision=revision, total_bytes=sum(n for n,_ in files.values()), sha256=result)
