"""Public publisher object IDs for one classic encoder-decoder checkpoint."""
from hashlib import sha1,sha256

REPO="Helsinki-NLP/opus-mt-en-de"
REVISION="6183067f769a302e3861815543b9f312c71b0ca4"
FILES={
    "README.md":(3312,"924fcbf5dd77fe2ba8de011a5d4a5172ad5443ff"),
    "config.json":(1335,"0a49d3f4024d5ea51560d51f29d75722d794fb16"),
    "generation_config.json":(293,"3d05a5bad924f2121cf5a006b36dfda02970289b"),
    "pytorch_model.bin":(297928209,"da068344b1b0c20e6d4a8f77f48e06646b90d679029006b18579e68977206bdd"),
    "source.spm":(768489,"e73d58f99c702eb1746e3dc55bc76255d7aa4a94"),
    "target.spm":(796845,"9dd0d88081be8d75fbc029762329cc11bfad07b9"),
    "tokenizer_config.json":(42,"c1fe32f77a961c887ae8266fbd92f4f583fe309a"),
    "vocab.json":(1273232,"0da41bcf74fa9a6af4855c7350e27819796d9ca9"),
}


def verify_asset(path,size,expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=size:raise ValueError("asset size/type")
    sha=sha256();git=sha1(f"blob {size}\0".encode()) if len(expected)==40 else None
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            sha.update(block)
            if git is not None:git.update(block)
    if (git or sha).hexdigest()!=expected:raise ValueError("publisher asset hash mismatch")
    return sha.hexdigest()
