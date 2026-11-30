"""Offline derivation: strip all six targeted weights from the shared checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

from harpq.integrity import sha256_file
from harpq.marian_assets import FILES, REVISION, verify_asset
from harpq.marian_bands import dense_levels, pack_fc2


CAL = [
    ("We need a bigger box.", "Wir brauchen eine größere Kiste."),
    ("The bus leaves in ten minutes.", "Der Bus fährt in zehn Minuten ab."),
    ("I put the flowers by the window.", "Ich habe die Blumen ans Fenster gestellt."),
    ("Who sent you this letter?", "Wer hat dir diesen Brief geschickt?"),
]
TEST = [
    ("The bridge was closed after the storm.", "Nach dem Sturm war die Brücke gesperrt."),
    ("Please turn the key slowly.", "Bitte drehen Sie den Schlüssel langsam."),
    ("My sister baked bread yesterday.", "Meine Schwester hat gestern Brot gebacken."),
    ("The museum opens at nine.", "Das Museum öffnet um neun Uhr."),
    ("Where did you find the map?", "Wo hast du die Karte gefunden?"),
    ("There is no milk in the fridge.", "Im Kühlschrank ist keine Milch."),
    ("They waited until the rain stopped.", "Sie warteten, bis der Regen aufhörte."),
    ("A small boat crossed the lake.", "Ein kleines Boot überquerte den See."),
    ("He forgot to lock the door.", "Er hat vergessen, die Tür abzuschließen."),
    ("We can meet in front of the station.", "Wir können uns vor dem Bahnhof treffen."),
    ("This machine uses less water.", "Diese Maschine verbraucht weniger Wasser."),
    ("Could you write down the address?", "Könnten Sie die Adresse aufschreiben?"),
]


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False, allow_nan=False)


def prepare(a):
    sys.path.append(str(a.spm))
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    from budget_scope import cgroup
    cgroup(4)
    for n, spec in FILES.items():
        verify_asset(a.assets/n, *spec)
    for name in ("core", "pack", "oracle"):
        (a.out/name).mkdir(mode=0o700)
    core, packs, oracle = (a.out/n for n in ("core", "pack", "oracle"))
    tok = MarianTokenizer.from_pretrained(a.assets, local_files_only=True)
    panel = {k: [{"src": tok(s).input_ids, "tgt": tok(text_target=t).input_ids} for s,t in rows]
             for k, rows in [("cal", CAL), ("test", TEST)]}
    if any(row["tgt"][-1] != tok.eos_token_id for rows in panel.values() for row in rows):
        raise ValueError("missing target EOS")
    save(core/"panel.json", panel)
    model = MarianMTModel.from_pretrained(a.assets, local_files_only=True, weights_only=True,
                                          torch_dtype=torch.float32).eval()
    model.config.to_json_file(core/"config.json", use_diff=False)
    state = model.state_dict()
    index, oracle_sha = [], {}
    for i in range(6):
        w = state.pop(f"model.decoder.layers.{i}.fc2.weight").numpy()
        index.append(pack_fc2(packs, i, w))
        levels = dense_levels(w)
        for tag, v in (("original", w), ("w4", levels[1]), ("w6", levels[2])):
            name = f"{tag}-{i}.npy"
            np.save(oracle/name, np.ascontiguousarray(v), allow_pickle=False)
            oracle_sha[name] = sha256_file(oracle/name)
    torch.save(state, core/"shared.pt")
    seal = dict(revision=REVISION, panel=sha256_file(core/"panel.json"),
                config=sha256_file(core/"config.json"), shared=sha256_file(core/"shared.pt"),
                frames=index, oracle=oracle_sha)
    save(core/"seal.json", seal)
    print("seal", sha256_file(core/"seal.json"), "cal/test targets",
          [sum(len(row["tgt"]) for row in panel[k]) for k in ("cal", "test")], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "spm", "out"):
        p.add_argument(key, type=Path)
    prepare(p.parse_args())
