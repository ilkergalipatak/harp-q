"""Capture a sealed 16-document Mistral panel, or qualify the same path on the old fit half."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from harpq.integrity import sha256_file
from harpq.mistral_spec import TOKENIZER_FILES
from protected_documents import sealed_ids
from replay_protected_teacher import ACT, GPU, capture, gpu_lock, historical


def run(args):
    if (args.panel is None) != (args.seal_pin is None):
        raise ValueError("fresh capture requires both panel folder and independent seal")
    rehearsal = args.panel is None
    if rehearsal:
        old, whole = historical(args.root)
        ids = whole[:16]
    else:
        from freeze_protected_documents import AUDITS, PLAY, SCREEN, TEST, TRAIN, VALID
        expected = dict(train=TRAIN, tokenizer=TOKENIZER_FILES, provenance=AUDITS,
                        comparison_inputs=dict(wiki_test=TEST, wiki_validation=VALID, play=PLAY,
                                               historical_screen=SCREEN))
        ids = sealed_ids((args.panel/"seal.json").read_bytes(), args.seal_pin,
                         (args.panel/"ids.npy").read_bytes(), expected)
    args.out.mkdir(mode=0o700)
    with gpu_lock(args.gpu):
        rec = capture(args.root, ids, args.out, gpu=args.gpu)
    rec.update(acts=rec.pop("captures"), panel_seal=args.seal_pin, admitted=not rehearsal,
               rehearsal=rehearsal, input_sha=sha256(ids.tobytes()).hexdigest(),
               batch_rows=32, real_documents=16)
    for i, pin in enumerate(rec["acts"]):
        path = args.out/f"{i:02}.bf16"
        if path.stat().st_size != 16*64*4096*2 or sha256_file(path) != pin:
            raise ValueError("persisted layer mismatch")
        if rehearsal:
            path = args.root/"mistral-refinement-regret-v1/pair-stripe.QIsoyn/act"/f"{i:02}.bf16"
            if sha256_file(path) != old["acts"][i]:
                raise ValueError("wrong historical teacher capture")
            with path.open("rb") as f:
                if sha256(f.read(16*64*4096*2)).hexdigest() != pin:
                    raise ValueError("new capture differs from archived fit half")
    if rehearsal:
        rec.update(old=ACT, matched_old_layers=32)
    with (args.out/"capture.json").open("x") as f:
        print(json.dumps(rec, sort_keys=True, allow_nan=False), file=f)
    print(sha256_file(args.out/"capture.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--seal-pin")
    parser.add_argument("--gpu", default=GPU)
    run(parser.parse_args())
