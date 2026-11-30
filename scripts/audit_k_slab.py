"""Replay the cold first-frame slab experiment without weights, CUDA or a live client."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from audit_k_cold import paired, verify_auth
from audit_k_host import GPU, MANIFEST, bounded, need, npfile, sha256_file, verify_admission
from audit_k_wire import match_head, read_increments
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request, score_events
from harpq.k_requests import PANEL
from harpq.k_slab import SLAB
from k_wire_weights import packet_inventory
from launch_k_host import SEAL, copy_design, slab_design, validate_oom
from launch_k_wire import AUTH_PRIMARY, auth_budgets


def slab_ledger(record, mode, index, cold):
    if mode == "parallel":
        need(record is None, "whole-frame control reported sliced reads")
        return
    count = sum((n + SLAB - 1) // SLAB for name, depth, _, _ in cold
                for n in index[name]["size"][:depth])
    need(mode in ("paced", "overlap") and isinstance(record, dict)
         and set(record) == {"size", "slabs", "read_ns", "overlap_ns"}
         and all(type(v) is int for v in record.values())
         and record["size"] == SLAB and record["slabs"] == count and record["read_ns"] > 0
         and 0 <= record["overlap_ns"] <= record["read_ns"]
         and (mode != "paced" or record["overlap_ns"] == 0), "invalid first-frame slice ledger")


def check_command(cmd, previous, tag, mode):
    expected = list(previous)
    need(previous[-2:] == ["--native-auth", "parallel"] and
         Path(cmd[8]).parts[-3:] == ("out", tag, "packet"), "wrong reference or destination")
    expected[8], expected[-1] = cmd[8], mode
    need(cmd == expected, "changed option other than first-frame reader")


def screening(plain, traced, limit):
    need(len(plain) == len(traced) == 4, "not four paired requests")
    complete = sum("failure" not in a and "failure" not in b for a, b in zip(plain, traced, strict=True))
    if complete != 4:
        return dict(valid=False, invest=False, complete=complete)
    first = mean(c["first"] for c in traced)
    ratio = first / mean(c["first"] for c in plain)
    share = mean(c["phases"]["host"] for c in traced) / (first * 1e6)
    within = all(c["peak"] <= limit for c in plain + traced)
    valid = within and .95 <= ratio <= 1.05
    return dict(valid=valid, invest=valid and share >= .1, complete=complete, within_host=within,
                traced_plain=ratio, host_share=share)


def audit(root, parent, fixture, manifest, copy_study=False):
    prior = bounded(parent / "audit.json", AUTH_PRIMARY)
    need(auth_budgets(prior, prior["expand_kernel"]) == {2, 4}, "unqualified first-read reference")
    index = bounded(manifest, MANIFEST)["index"]
    seal = bounded(fixture / "wire-weights/seal.json", SEAL)
    inventory = packet_inventory(manifest)
    ids = npfile(fixture / "panel/ids.npy", PANEL)
    cases, lines, groups = {}, [], set()
    design = copy_design if copy_study else slab_design
    for tag, row, history, _, g, _ in design():
        mode = "parallel" if copy_study else tag.rsplit("-", 1)[1]
        traced = copy_study and tag.endswith("-trace")
        reference_tag = f"c{tag[1]}-g{g}-r{row}-{history}-parallel"
        prev = prior["cases"][reference_tag]
        old = parent / "out" / reference_tag
        ref = bounded(old / "packet/run.json", prev["run"])
        old_cmd = bounded(old / "stream/raw.json", prev["wire"])["command"]
        d = root / "out" / tag
        packet, stream = d / "packet", d / "stream"
        lines.append("START " + tag)
        if (d / "failure.json").exists():
            failure = json.loads((d / "failure.json").read_bytes())
            validate_oom(failure, tag, g)
            need(not (stream / "raw.json").exists() and failure["unit"] not in groups, "conflicting failure")
            groups.add(failure["unit"])
            cases[tag] = dict(failure="oom-kill", evidence=sha256_file(d / "failure.json"))
            lines.append("OOM " + tag)
            continue
        raw = json.loads((stream / "raw.json").read_bytes())
        r = json.loads((packet / "run.json").read_bytes())
        cmd = raw["command"]
        need(not traced or cmd[-1] == "--copy-trace", "missing copy trace flag")
        check_command(cmd[:-1] if traced else cmd, old_cmd, tag, mode)
        for idle in (raw["idle"], r["idle"]):
            verify_admission(GPU, idle)
        events = dict(v.split() for v in raw["memory_events"].splitlines())
        need((raw["gpu"], raw["row"], raw["mode"], raw["panel"], raw["rc"], raw["limit"],
              raw["swap"], raw["swap_current"], raw["client_vram_cap"], raw["cold"]["seal"], raw["cold"]["arm"])
             == (GPU, row, history, PANEL, 0, g << 30, 0, 0, None, SEAL, "packet")
             and 0 < raw["peak"] and raw["filesystem_cold_verified"] is True
             and sha256_file(stream / "stderr") == raw["stderr"]
             and raw["cgroup"] not in groups and raw["cgroup"].endswith(".scope")
             and events["oom"] == events["oom_kill"] == "0", "wrong request envelope")
        groups.add(raw["cgroup"])
        check_cold_pages(inventory, seal["packet"], raw["cold"])
        match_head(r, ref, raw)
        need(raw["request"] == encode_request(ids[row].tolist(), 8, history), "different input")
        clock = score_events(raw["launch"], raw["events"], raw["request"], history)
        scores = npfile(packet / "scores.npy", ref["scores"])
        need(scores.dtype == np.float32 and scores.shape == (8, 32000) and np.isfinite(scores).all()
             and clock == json.loads((stream / "scores.json").read_bytes())
             and clock["stop"] == r["stop"] == "horizon"
             and clock["tokens"] == scores.argmax(axis=1).tolist() == [v["token"] for v in r["steps"]]
             and clock["last_inputs"] == [v["input"] for v in r["steps"]], "score or clock mismatch")
        first = r["steps"][0]
        cold = first["traffic"]
        record = first["scope"].get("slab")
        slab_ledger(record, mode, index, cold)
        need(len(cold) == 224 and sum(k for _, k, _, _ in cold) == 480, "missing projection or stage")
        for i, (step, frozen) in enumerate(zip(r["steps"], ref["steps"], strict=True)):
            s = step["scope"]
            need(("cold_copy" in s) == (traced and i == 0), "missing or unplanned copy profiling")
            need(s.get("slab") == record and ("slab" in s) == (mode != "parallel")
                 and not s.get("cold_jobs") and "cold_profile" not in s
                 and s.get("expanded") == frozen["scope"].get("expanded")
                 and step["memory"] == frozen["memory"], "different warm path, GPU memory or native expansion")
            verify_auth(s["auth"], mode, index, r["slots"], cold, step["traffic"], i)
        cases[tag] = dict(run=sha256_file(packet / "run.json"), wire=sha256_file(stream / "raw.json"),
                          scores=r["scores"], first=clock["ttft_ns"] / 1e6, forward=first["ns"] / 1e6,
                          gaps=[v / 1e6 for v in clock["decode_ns"]], peak=raw["peak"], slab=record,
                          reads=read_increments(raw["client_io"], 9, r["pid"]))
        if traced:
            from harpq.k_anchor import WIDTH, layout
            from harpq.k_copy_trace import account
            expected = []
            for name, depth, file, uploaded in cold:
                m = index[name]
                stages = []
                for i, width in enumerate(WIDTH[m["kind"]][:depth]):
                    body, total = layout(name, m["kind"], *m["shape"], i)
                    stages.append((total, body, width))
                need((sum(s[0] for s in stages), sum(s[1] for s in stages)) == (file, uploaded),
                     "cold frame/file or body/H2D bill mismatch")
                expected.append((name, stages))
            cases[tag]["phases"] = account(first["scope"]["cold_copy"], expected, first["ns"])
        lines.append("DONE " + tag)
    need((root / "runs.log").read_text().splitlines() == lines, "missing or reordered trial")
    summary = {}
    for g in (2, 4):
        if copy_study:
            arms = {m: [cases[f"p{rep}-g{g}-r{row}-{h}-{m}"] for rep in (0, 1)
                        for row, h in ((1, "own"), (3, "common"))] for m in ("plain", "trace")}
            gate = screening(arms["plain"], arms["trace"], g << 30)
            r = summary[g] = dict(screen=gate)
            if gate["complete"] == 4:
                for mode, records in arms.items():
                    gaps = [z for v in records for z in v["gaps"]]
                    r[mode] = dict(first=mean(v["first"] for v in records), forward=mean(v["forward"] for v in records),
                                   warm=mean(gaps), p95=float(np.quantile(gaps,.95)), peak=max(v["peak"] for v in records))
                r["phases_ns"] = {k: mean(c["phases"][k] for c in arms["trace"])
                                  for k in ("read", "auth", "host", "device", "other")}
            continue
        arms = {m: [cases[f"l{rep}-g{g}-r{row}-{h}-{m}"] for rep in (0, 1)
                    for row, h in ((1, "own"), (3, "common"))] for m in ("parallel", "paced", "overlap")}
        result = summary[g] = {}
        for m, records in arms.items():
            failed = sum("failure" in v for v in records)
            if failed:
                result[m] = dict(planned=4, failed=failed)
                continue
            gaps = [z for v in records for z in v["gaps"]]
            result[m] = dict(first=mean(v["first"] for v in records), forward=mean(v["forward"] for v in records),
                             warm=mean(gaps), p95=float(np.quantile(gaps, .95)), peak=max(v["peak"] for v in records))
            if m != "parallel":
                for key in ("read_ns", "overlap_ns", "slabs"):
                    result[m][key] = mean(v["slab"][key] for v in records)
        result["contrasts"] = {f"{a}:{b}": paired(arms[a], arms[b], g << 30)
                               for a, b in (("parallel", "overlap"), ("parallel", "paced"), ("paced", "overlap"))}
    return dict(parent=AUTH_PRIMARY, seal=SEAL, cases=cases, summary=summary, formal_gate=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "parent", "fixture", "manifest"):
        p.add_argument(n, type=Path)
    p.add_argument("--copy-study", action="store_true")
    print(json.dumps(audit(**vars(p.parse_args())), sort_keys=True, allow_nan=False))
