"""Matched-window opportunity from the archived Marian trace, not a new hardware clock."""
import argparse
import json
from pathlib import Path

from audit_marian_bands import read, require
from audit_marian_clock import ledger
from audit_marian_phases import report
from harpq.marian_fetch import same_layer_room

PRIMARY = "ede3c8661e4515a4973d329ce0150e92b98283287486648c14046aaa7cf544b5"


def screen(study):
    d = study / "fetch-split-v1"
    old = read(d / "audited-v2.json", PRIMARY)
    replay = json.dumps(report(study, d, old["ledger"], split=True), sort_keys=True, allow_nan=False)
    require(replay + "\n" == (d / "audited-v2.json").read_text(), "original four periods")
    pins = ledger(d / "receipts.sha256")
    cells = []
    for i in (1, 2):
        cell = old["periods"][i]
        m = read(d / f"p{i}/manifest.json", pins[f"p{i}/manifest.json"])
        segments = read(d / f"p{i}/part-016.json", m["parts"][0])
        totals = [same_layer_room(bytes.fromhex(s["sources"]), bytes.fromhex(s["bands"]),
                                  s["phase"], s["fetch_records"]) for s in segments]
        n, raw, base, matched = map(sum, zip(*totals, strict=True))
        require(n == cell["continuation_file_misses"] and raw == cell["fetch_ns"][0]
                and 0 < matched <= min(raw, base) and max(raw, base) <= cell["decode_ns"],
                "unreconciled time or misses")
        cells.append(dict(period=i, segments=len(segments), positions=cell["n"], misses=n, preadv_ns=raw,
                          base_on_miss_ns=base, matched_ns=matched, decoder_ns=cell["decode_ns"],
                          read_share=raw/cell["decode_ns"], matched_share=matched/cell["decode_ns"]))
    return dict(source=PRIMARY, periods=cells, admit_live_profile=all(c["matched_share"] >= .05 for c in cells),
                actual_speedup_measured=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Marian wmt-study directory")
    print(json.dumps(screen(parser.parse_args().study), sort_keys=True, allow_nan=False))
