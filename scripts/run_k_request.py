"""Single frozen K request, fresh process, native fused or dense replay, no other model visible."""
import argparse
from pathlib import Path

from harpq.k_requests import KERNEL
from harpq.k_witness import WitnessReader
from k_lookahead_device import AheadResident
from run_k_fused import CountDense, GPU, PathMonitor, run, sha256_file, wsl


class TransferMonitor(PathMonitor):
    def scope(self):
        s=super().scope()
        if self.engine is not None and hasattr(self.engine,"ring"):
            s["transfer"]=self.engine.stats()
            r=self.engine.reader
            if hasattr(r,"auth_receipt"):s["auth"]=r.auth_receipt()
            if hasattr(r,"attest_receipt"):s["attestation"]=r.attest_receipt()
            if hasattr(r,"slab_receipt"):s["slab"]=r.slab_receipt()
            if getattr(r,"report",None) and r.report["reads"]:s["cold_profile"]=r.finish()
            if getattr(self.engine,"cold_jobs",None):
                s["cold_jobs"],self.engine.cold_jobs=self.engine.cold_jobs,[]
            if getattr(self.engine,"expanded",None):
                s["expanded"],self.engine.expanded=self.engine.expanded,[]
                if getattr(self.engine,"prompt_clock",None) is not None:
                    s["prompt_events"]=self.engine.prompt_clock.finish()
                    self.engine.prompt_clock=None
                if getattr(self,"copy_clock",None) is not None:
                    s["cold_copy"]=self.copy_clock.finish()
                    self.copy_clock=None
                if getattr(self,"body_upload",None) is not None:
                    s["body_upload"]=self.body_upload.finish()
                    self.body_upload=None
        return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("parent","packs","cert","cal","lib","out","kernel"):
        p.add_argument(n, type=Path)
    p.add_argument("hidden", nargs=3, type=Path)
    p.add_argument("--arm", choices=("dense","ahead","pair","timeline","same","same-time","host-fp32","host-q8","host-q8x2"), required=True)
    p.add_argument("--host-lib", type=Path)
    p.add_argument("--host-sha")
    p.add_argument("--gib", type=int, choices=(2,4), required=True)
    p.add_argument("--row", type=int, choices=range(4), required=True)
    p.add_argument("--fresh-history", choices=("own","common"), required=True)
    p.add_argument("--wire",action="store_true",help="consume and emit the existing live-token wire protocol")
    p.add_argument("--curve48",action="store_true",help="measure the sealed 48-token 2 GiB arrival curve")
    p.add_argument("--fused-head",action="store_true",help="use the sealed K kernel for the single-vector vocabulary head")
    p.add_argument("--stall-trace",action="store_true",help="record frame-service and future-wait intervals")
    p.add_argument("--window",action="store_true",help="two pending disk bundles from this declared dense token")
    p.add_argument("--qkv",choices=("separate","group"),help="single-token resident RAM attention triplets")
    p.add_argument("--native-rows",action="store_true",help="compact authenticated full RAM FFN planes on admission")
    p.add_argument("--attention-layout",action="store_true",help="same host/GPU bytes, prioritize attention weights")
    p.add_argument("--cold",choices=("profile","sha","pipe","both"),help="only the initial compulsory projection reads")
    p.add_argument("--native-auth",choices=("serial","parallel","paced","overlap"),help="count first-read checks with native prefill fixed")
    p.add_argument("--copy-trace",action="store_true",help="time serial cold read/verify and pageable host staging/upload calls")
    p.add_argument("--attestation",nargs=2,metavar=("TABLE","PUBLISHER_PIN"))
    p.add_argument("--prompt-events",action="store_true",help="profile only the 16-token attested prefill")
    p.add_argument("--body-upload",action="store_true",help="upload verified immutable bodies during first demand")
    p.add_argument("--capture-block2",action="store_true",help="untimed seven-step FFN oracle")
    p.add_argument("--warm-span",type=Path,help="sample warm-forward device activity on the attested 4 GiB client")
    p.add_argument("--expand-lib",type=Path);p.add_argument("--expand-sha")
    p.add_argument("--ffn",choices=("share","pair"));p.add_argument("--pair-lib",type=Path);p.add_argument("--pair-sha")
    p.add_argument("--stage-budget",choices=("size","keep"))
    p.add_argument("--stripe",choices=("serial","overlap"))
    p.add_argument("--island",choices=("split","rows"));p.add_argument("--island-rows-lib",type=Path)
    a = p.parse_args()
    if a.warm_span and not (a.attestation and a.gib==4 and a.attention_layout and not
                            (a.curve48 or a.body_upload or a.capture_block2 or a.prompt_events)):
        p.error("warm clock needs the frozen short attested client")
    capture = None
    if a.capture_block2:
        if not (a.attestation and a.gib==4 and a.attention_layout and not
                (a.prompt_events or a.body_upload or a.curve48)):
            p.error("block capture requires the short attested 4 GiB client")
        from k_ffn_probe import BlockCapture
        capture = BlockCapture()
    if (a.prompt_events or a.body_upload) and not (a.attestation and a.gib==4 and a.attention_layout
            and not a.curve48 and not (a.prompt_events and a.body_upload)):
        p.error("prompt clock requires the selected short 4 GiB attestation path")
    if a.attestation and (a.native_auth!="parallel" or a.copy_trace or a.stripe):
        p.error("enrollment study requires the qualified parallel-auth configuration")
    if a.copy_trace and (a.native_auth!="parallel" or a.stripe or a.curve48):
        p.error("copy trace requires the unmodified short, parallel-auth client")
    if a.stripe and not (a.native_auth=="parallel" and a.gib==4 and a.attention_layout):
        p.error("FFN stripes require the frozen parallel-auth 4 GiB attention placement")
    if a.native_auth and (not a.expand_lib or not a.wire or a.cold or a.ffn or a.stage_budget
                          or a.qkv or a.native_rows or a.stall_trace or a.island):
        p.error("first-read A/B requires the frozen native expansion path")
    if a.island or a.island_rows_lib:
        if (not a.island or a.stage_budget!="keep" or a.arm!="host-q8x2" or not a.fused_head
                or (a.island=="rows")!=bool(a.island_rows_lib) or
                (a.island_rows_lib and sha256_file(a.island_rows_lib)!="d129131aed80f896c12a391c38402f0f968c9024e337826164bdd640b6ec2633")):
            p.error("island requires verified demand retention and corrected dots")
    if a.stage_budget and not (a.expand_lib and a.gib==4 and a.attention_layout and not a.ffn):
        p.error("stage budget requires the unchanged selected 4 GiB FFN path")
    if a.ffn or a.pair_lib or a.pair_sha:
        if not (a.ffn and a.expand_lib and a.gib==4 and a.attention_layout and
                ((a.ffn=="share" and not a.pair_lib and not a.pair_sha) or
                 (a.ffn=="pair" and a.pair_lib and sha256_file(a.pair_lib)==a.pair_sha))):
            p.error("gate/up requires the selected 4 GiB path and a sealed native pair if used")
    if a.expand_lib is not None or a.expand_sha is not None:
        if not (a.expand_lib and a.expand_sha and not a.cold and a.arm=="host-q8x2" and a.fused_head
                and (a.window if a.gib==2 else a.attention_layout) and sha256_file(a.expand_lib)==a.expand_sha):
            p.error("unsealed native prefill or incompatible path")
    if a.cold and (a.arm!="host-q8x2" or not a.fused_head or (not a.window if a.gib==2 else not a.attention_layout)):
        p.error("cold study requires the selected warm path")
    if a.attention_layout and (a.gib!=4 or a.arm!="host-q8x2" or not a.fused_head or
                               a.window or a.stall_trace or a.qkv or a.native_rows):
        p.error("placement comparison requires the original corrected 4 GiB path")
    if a.native_rows and (a.gib!=4 or a.arm!="host-q8x2" or not a.fused_head or a.window or a.stall_trace or a.qkv):
        p.error("native-row experiment requires the unchanged GPU attention path")
    if a.qkv and (a.gib!=4 or a.arm!="host-q8x2" or not a.fused_head or a.window or a.stall_trace):
        p.error("QKV trial requires the uninstrumented corrected 4 GiB head path")
    if ((a.stall_trace or a.window) and not (a.fused_head and a.arm=="host-q8x2")) or (a.stall_trace and a.window):
        p.error("use one diagnostic with the corrected host and fused head")
    if a.fused_head and a.arm not in ("pair","host-q8x2"):
        raise ValueError("head trial requires the certified pair or corrected host path")
    if sha256_file(a.kernel) != KERNEL:
        raise ValueError("different kernel")
    if a.curve48 and not (a.wire and a.gib==2 and a.window and a.expand_lib):
        p.error("48 selections require the frozen 2 GiB window serving path")
    a.mode, a.extra, a.horizon = "packed", 800, 48 if a.curve48 else 8
    staged=a.arm not in ("dense","ahead")
    mon = TransferMonitor(a.gib) if staged else PathMonitor(a.gib)
    mon.digest = KERNEL

    def factory(*args):
        opts = dict(ram={2:384,4:2304}[a.gib]<<20, gpu=512<<20, extra=800<<20, tail_ram=512<<20)
        if a.arm == "dense":
            mon.engine = CountDense(*args, **opts)
        else:
            cls=AheadResident
            if staged:
                from k_transfer_device import TransferResident
                cls=TransferResident
                opts["timeline"]=a.arm in ("timeline","same-time")
                opts["shared_stream"]=a.arm in ("same","same-time")
                if a.arm.startswith("host-"):
                    from k_host_device import HostResident
                    cls=HostResident
                    if a.stripe:
                        from k_stripe_device import StripeResident
                        cls=StripeResident
                        opts["stripe_mode"]=a.stripe
                    if a.stage_budget:
                        from k_stage_budget_device import StageBudgetResident
                        cls=StageBudgetResident
                        if a.island:
                            from k_island_device import IslandResident,NativeIsland
                            cls=IslandResident if a.island=="split" else NativeIsland
                            if a.island_rows_lib:opts["rows_lib"]=a.island_rows_lib
                    if a.ffn:
                        from k_gate_device import GateResident
                        cls=GateResident;opts.update(gate_mode=a.ffn,pair_lib=a.pair_lib)
                    if a.stall_trace:
                        from k_stall_device import StallResident
                        cls=StallResident
                        opts["timeline"]=True
                    if a.window:
                        from k_window_device import WindowResident
                        cls=WindowResident
                    if a.qkv:
                        from k_qkv_device import QkvResident
                        cls=QkvResident
                        opts["qkv_mode"]=a.qkv
                    if a.native_rows:
                        from k_rows_device import RowResident
                        cls=RowResident
                    opts.update(host_lib=a.host_lib,host_sha=a.host_sha,host_mode=a.arm[5:])
            reader=WitnessReader
            if a.attestation:
                from harpq.k_attest import attested_reader
                from run_k_aux_memory import MANIFEST
                reader=attested_reader(Path(a.attestation[0]),a.attestation[1],MANIFEST)
            elif a.native_auth:
                if a.native_auth in ("paced","overlap"):
                    from harpq.k_slab import slab_reader
                    reader=slab_reader(a.native_auth)
                else:
                    from harpq.k_cold import counted_reader
                    reader=counted_reader(a.native_auth)
            if a.cold:
                from harpq.k_cold import ConcurrentReader,ProfileReader
                if a.cold=="profile":reader=ProfileReader
                if a.cold in ("sha","both"):reader=ConcurrentReader
                if a.cold in ("pipe","both"):
                    from k_prefill_device import PrefillThenWindow,PrefillThenHost
                    cls=PrefillThenWindow if a.gib==2 else PrefillThenHost
            mon.engine = cls(*args, **opts, library=a.kernel, reader_type=reader)
            if a.expand_lib:
                from k_expand_device import install
                if a.prompt_events:
                    from k_prompt_events import PromptEvents
                    mon.engine.prompt_clock=PromptEvents()
                install(mon.engine,a.expand_lib,getattr(mon.engine,"prompt_clock",None))
            if a.attention_layout:
                from harpq.k_place import attention_layout
                from harpq.k_resident import cost
                e=mon.engine
                if e.host or e.device or e.ring:raise ValueError("placement must precede model demand")
                e.slots=attention_layout({n:cost(n,m)[1] for n,m in e.reader.index.items()},e.slots)
                e.capacity=e.staging_capacity()
                if a.stage_budget:e.configure_stage(a.stage_budget)
            mon.engine.reader.select(mon.engine.reader.index.keys() - mon.engine.slots.keys())
            if a.copy_trace or a.prompt_events:
                from harpq.k_copy_trace import ColdCopyTrace
                mon.copy_clock=ColdCopyTrace(mon.engine)
            if a.body_upload:
                from k_body_upload import BodyUpload
                mon.body_upload=BodyUpload(mon.engine)
            if capture is not None:
                capture.attach(mon.engine)
        return mon.engine

    try:
        with wsl.gpu_lock(GPU):
            run(a, factory, mon)
            if capture is not None:
                capture.save(a.out / "block2.npz")
    finally:
        if mon.engine is not None and a.arm != "dense":
            if hasattr(mon.engine,"cold_worker"):mon.engine.cold_worker.close()
            if getattr(mon.engine,"ring",None) is not None:mon.engine.ring.close()
            mon.engine.ahead.close()
            mon.engine.reader.close()
