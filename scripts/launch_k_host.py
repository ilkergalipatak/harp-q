"""Private-cold 4 GiB wire comparison, no new downloads or warm uncharged model."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4
from harpq.integrity import sha256_file
from harpq.k_requests import KERNEL, PANEL

ARMS = ("pair","host-fp32","host-q8")
SEAL = "7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57"


def design(correction=False):
    for rep in range(2):
        for row,h in ((0,"common"),(2,"own")):
            base=("pair","host-q8x2") if correction else ARMS
            arms=(base if row==0 else base[1:]+base[:1])
            for arm in (arms if rep==0 else reversed(arms)):
                yield f"h{rep}-r{row}-{h}-{arm}",row,h,arm


def head_design():
    base=(("pair",False),("host-q8x2",False),("host-q8x2",True))
    for rep in (0,1):
        for g in ((4,2) if rep==0 else (2,4)):
            for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
                n=(g//2+i)%3
                arms=base[n:]+base[:n]
                for arm,head in (arms if rep==0 else reversed(arms)):
                    yield f"d{rep}-g{g}-r{row}-{h}-{arm}"+("-head" if head else ""),row,h,arm,g,head


def stall_design():
    for rep in (0,1):
        for g in ((2,4) if not rep else (4,2)):
            for row,h in (((1,"own"),(3,"common")) if not rep else ((3,"common"),(1,"own"))):
                yield f"s{rep}-g{g}-r{row}-{h}",row,h,"host-q8x2",g,True


def window_design():
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            for window in ((False,True) if i==rep else (True,False)):
                yield f"w{rep}-g2-r{row}-{h}-"+("window" if window else "base"),row,h,"host-q8x2",2,True


def qkv_design():
    modes=("base","separate","group")
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            arms=modes[i:]+modes[:i]
            for mode in (arms if not rep else reversed(arms)):
                yield f"q{rep}-g4-r{row}-{h}-{mode}",row,h,"host-q8x2",4,True


def rows_design(placement=False):
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            candidate="layout" if placement else "rows"
            for mode in (("base",candidate) if i==rep else (candidate,"base")):
                yield f"n{rep}-g4-r{row}-{h}-{mode}",row,h,"host-q8x2",4,True


def cold_design(profile):
    modes=("base","sha","pipe","both")
    for rep in (range(1) if profile else range(2)):
        for g in ((2,4) if not rep else (4,2)):
            for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
                offset=(i+g//2)%4;arms=modes[offset:]+modes[:offset]
                for m in (("profile",) if profile else (arms if not rep else reversed(arms))):
                    yield f"c{rep}-g{g}-r{row}-{h}-{m}",row,h,"host-q8x2",g,True


def validate_oom(rec,tag,g):
    unit=rec["unit"];journal=rec["journal"];mode=tag.rsplit("-",1)[1]
    gate=(tag.startswith("g") and mode in ("base","share","pair")) or (tag.startswith("t") and mode in ("base","size","keep"))
    gate=gate or (tag.startswith("i") and mode in ("base","split","rows"))
    auth=(tag.startswith("c") and mode in ("serial","parallel")) or bool(
        re.fullmatch(rf"l[01]-g{g}-(r1-own|r3-common)-(parallel|paced|overlap)",tag) and g in (2,4))
    stripe=bool(re.fullmatch(r"z[01]-g4-(r1-own|r3-common)-(cpu|serial|overlap)",tag)) and g==4
    copy=bool(re.fullmatch(rf"p[01]-g{g}-(r1-own|r3-common)-(plain|trace)",tag)) and g in (2,4)
    att=bool(re.fullmatch(rf"a[01]-g{g}-(r1-own|r3-common)-(parallel|attested)",tag)) and g in (2,4)
    starts=[line for line in journal if line.startswith(f"Started {unit} - [systemd-run] ")]
    if not (re.fullmatch(r"[a-zA-Z0-9-]+\.scope",unit) and rec["rc"]!=0 and len(starts)==1
            and f"/out/{tag}/stream " in starts[0] and f" --gib {g} " in starts[0]
            and (f" --cold {mode}." in starts[0] if not (gate or auth or stripe or copy or att) and mode not in ("base","expand") else " --cold " not in starts[0])
            and (not auth or f" --native-auth {mode}." in starts[0])
            and (not stripe or starts[0].endswith(" --native-auth parallel"+("" if mode=="cpu" else " --stripe "+mode)+"."))
            and (not copy or starts[0].endswith(" --native-auth parallel"+(" --copy-trace" if mode=="trace" else "")+"."))
            and (not att or (starts[0].endswith(" --native-auth parallel.") if mode=="parallel" else
                             " --native-auth parallel --attestation " in starts[0] and "fixture.hqat " in starts[0]))
            and ((" --expand-lib " in starts[0])==(gate or auth or stripe or copy or att or mode=="expand"))
            and f"{unit}: Failed with result 'oom-kill'." in journal):
        raise ValueError(f"uncertified process failure for {tag}")


def record_oom(d,tag,g,unit,rc):
    for attempt in range(6):
        journal=subprocess.run(["journalctl","--user","-u",unit,"--no-pager","-o","cat"],
                               check=True,capture_output=True,text=True).stdout.splitlines()
        rec=dict(unit=unit,rc=rc,journal=journal)
        try:validate_oom(rec,tag,g)
        except ValueError:
            if attempt==5:raise
            time.sleep(.25)
        else:break
    with (d/"failure.json").open("x") as f:json.dump(rec,f,sort_keys=True)


def resume_cold(y,trials,tag,unit):
    tags=[t[0] for t in trials];i=tags.index(tag)
    old=(y/"runs.log").read_text();prefix,sep,trace=old.partition("Traceback")
    if (not sep or not trace.rstrip().endswith("died with <Signals.SIGTERM: 15>.") or
        f"/out/{tag}/stream" not in trace or "'MemorySwapMax=0'" not in trace or
        f"'MemoryMax={trials[i][4]}G'" not in trace or prefix.splitlines()!=
        [f"{event} {t}" for t in tags[:i] for event in ("START","DONE")]+["START "+tag] or
        not all((y/"out"/t/"stream/raw.json").is_file() for t in tags[:i])):
        raise ValueError("resume does not match interrupted prefix")
    d=y/"out"/tag
    if (d/"failure.json").exists():
        old_rec=json.loads((d/"failure.json").read_bytes())
        if (old_rec["unit"],old_rec["rc"])!=(unit,-15):raise ValueError("different interrupted unit")
        validate_oom(old_rec,tag,trials[i][4])
    else:record_oom(d,tag,trials[i][4],unit,-15)
    print("RESUME AFTER",tag,flush=True)
    return trials[i+1:]


def launch(a):
    r,y,x=a.parent,a.study,a.previous
    fixture=x/"wire-weights"; panel=x/"panel/ids.npy"; cert=a.original.parent/"out/certify/result.json"
    if [sha256_file(p) for p in (a.host,a.kernel,panel,fixture/"seal.json")]!=[a.sha,KERNEL,PANEL,SEAL]:
        raise ValueError("unsealed input")
    trials=head_design() if a.heads else ((*trial,4,False) for trial in design(a.correction))
    if a.stalls:trials=stall_design()
    if a.windows:trials=window_design()
    if a.qkv:trials=qkv_design()
    if a.rows:trials=rows_design()
    if a.placement:trials=rows_design(True)
    if a.cold:trials=cold_design(a.cold=="profile")
    if a.expand_lib:
        if sha256_file(a.expand_lib)!=a.expand_sha:raise ValueError("unsealed expansion library")
        trials=expand_design()
    if a.auth_parent:
        from launch_k_wire import KEEP_PARENT,CORRECTED_HOST,expand_qualified
        from audit_k_tail import bounded
        proof=bounded(a.auth_parent/"audit.json",KEEP_PARENT)
        if (not a.expand_lib or a.pair_lib or a.stage_study or a.island_study or a.sha!=CORRECTED_HOST
                or proof["fixture"]!=SEAL or not expand_qualified(proof,a.expand_sha)):
            raise ValueError("first-read comparison requires the qualified native expander")
        trials=expand_design(auth=True)
    if a.stripe_parent:
        from harpq.k_stripe import design as stripe_design, PARENT
        from launch_k_wire import auth_budgets,CORRECTED_HOST
        from audit_k_tail import bounded
        if (not a.expand_lib or a.auth_parent or a.pair_lib or a.stage_study or a.island_study
                or a.sha!=CORRECTED_HOST or 4 not in auth_budgets(bounded(a.stripe_parent/"audit.json",PARENT),a.expand_sha)):
            raise ValueError("striped FFNs require the qualified 4 GiB parallel-auth client")
        trials=stripe_design()
    if a.copy_study and not a.slab_parent:raise ValueError("missing native-auth parent for copy profiling")
    if a.attest_study and (not a.slab_parent or a.copy_study):raise ValueError("missing or conflicting attestation parent")
    if a.slab_parent:
        from launch_k_wire import auth_budgets,AUTH_PRIMARY,CORRECTED_HOST
        from audit_k_tail import bounded
        if (not a.expand_lib or any((a.stripe_parent,a.auth_parent,a.pair_lib,a.stage_study,a.island_study))
                or a.sha!=CORRECTED_HOST or auth_budgets(bounded(a.slab_parent/"audit.json",AUTH_PRIMARY),a.expand_sha)!={2,4}):
            raise ValueError("requires qualified full-frame first-read path at both budgets")
        trials=copy_design() if a.copy_study else slab_design()
        if a.attest_study:
            from screen_k_attest import TABLE,budgets
            trials=attest_design(budgets(a.attest_study))
    if a.pair_lib:
        if not a.expand_lib or sha256_file(a.pair_lib)!=a.pair_sha:raise ValueError("unsealed gate study")
        trials=gate_design()
    if a.stage_study:
        if not a.expand_lib or a.pair_lib:raise ValueError("invalid stage budget study")
        trials=gate_design(staging=True)
    if a.island_study:
        if not a.expand_lib or a.pair_lib or a.stage_study or sha256_file(a.island_study)!="d129131aed80f896c12a391c38402f0f968c9024e337826164bdd640b6ec2633":
            raise ValueError("invalid resident FFN study")
        trials=gate_design(island=True)
    if a.resume_after or a.resume_unit:
        if not (a.cold=="timing" and a.resume_after and a.resume_unit):raise ValueError("invalid resume")
        trials=resume_cold(y,list(trials),a.resume_after,a.resume_unit)
    for tag,row,h,arm,g,head in trials:
        d=y/"out"/tag; out=d/"packet"; out.mkdir(parents=True,mode=0o700)
        cmd=["systemd-run","--user","--quiet","--scope","-p",f"MemoryMax={g}G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        allowed=[Path(sys.prefix),r/"lib",y/"src",a.kernel,a.lib,cert,panel,fixture/"seal.json",fixture/"packet"]
        if a.attest_study and tag.endswith("-attested"):allowed.append(a.attest_study/"fixture.hqat")
        use_expand=a.expand_lib and (a.slab_parent or a.stripe_parent or a.auth_parent or a.pair_lib or a.stage_study or a.island_study or tag.endswith("-expand"))
        if a.island_study and tag.endswith("-rows"):allowed.append(a.island_study)
        if use_expand:allowed.append(a.expand_lib)
        if a.pair_lib and tag.endswith("-pair"):allowed.append(a.pair_lib)
        if arm!="pair":allowed.extend([a.host,a.llama_lib])
        for p in allowed:cmd+=["--ro-bind",p,p]
        for p in (d,y/"tmp",Path.home()/".cache/harpq-gpu-locks"):cmd+=["--bind",p,p]
        cmd+=["--chdir",y/"src","--",sys.executable,"-u","scripts/measure_anchor_wire.py"]
        if a.qkv or a.rows or a.placement or a.cold or a.expand_lib:cmd.append("--client-io")
        cmd+=["--k-fixture",
              fixture,SEAL,panel,PANEL,str(row),"8",h,str(g),d/"stream",sys.executable,"-u","scripts/run_k_request.py",
              r,fixture/"packet",cert,panel,a.lib,out,a.kernel,*a.hidden,"--gib",str(g),"--arm",arm,
              "--row",str(row),"--fresh-history",h,"--wire"]
        if arm!="pair":cmd+=["--host-lib",a.host,"--host-sha",a.sha]
        if head:cmd.append("--fused-head")
        if a.stalls:cmd.append("--stall-trace")
        if a.windows and tag.endswith("-window"):cmd.append("--window")
        if a.qkv and not tag.endswith("-base"):cmd+=["--qkv",tag.rsplit("-",1)[1]]
        if a.rows and tag.endswith("-rows"):cmd.append("--native-rows")
        if a.placement and tag.endswith("-layout"):cmd.append("--attention-layout")
        if a.cold:
            cmd.append("--window" if g==2 else "--attention-layout")
            if not tag.endswith("-base"):cmd+=["--cold",tag.rsplit("-",1)[1]]
        if a.expand_lib:
            cmd.append("--window" if g==2 else "--attention-layout")
            if use_expand:cmd+=["--expand-lib",a.expand_lib,"--expand-sha",a.expand_sha]
        if a.pair_lib and not tag.endswith("-base"):
            cmd+=["--ffn",tag.rsplit("-",1)[1]]
            if tag.endswith("-pair"):cmd+=["--pair-lib",a.pair_lib,"--pair-sha",a.pair_sha]
        if a.stage_study and not tag.endswith("-base"):cmd+=["--stage-budget",tag.rsplit("-",1)[1]]
        if a.island_study:
            cmd+=["--stage-budget","keep"]
            if not tag.endswith("-base"):cmd+=["--island",tag.rsplit("-",1)[1]]
            if tag.endswith("-rows"):cmd+=["--island-rows-lib",a.island_study]
        if a.auth_parent or a.slab_parent:cmd+=["--native-auth","parallel" if a.copy_study or a.attest_study else tag.rsplit("-",1)[1]]
        if a.attest_study and tag.endswith("-attested"):cmd+=["--attestation",a.attest_study/"fixture.hqat",TABLE]
        if a.copy_study and tag.endswith("-trace"):cmd.append("--copy-trace")
        if a.stripe_parent:
            cmd+=["--native-auth","parallel"]
            if not tag.endswith("-cpu"):cmd+=["--stripe",tag.rsplit("-",1)[1]]
        print("START",tag,flush=True)
        track=a.cold=="timing" or a.expand_lib
        if track:
            unit=f"run-r{uuid4().hex}.scope"  # same transient-scope convention as systemd-run
            cmd.insert(2,"--unit="+unit)
        with (d/"log").open("x") as log:
            rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=not track,timeout=300).returncode
        if rc:
            record_oom(d,tag,g,unit,rc)
            print("OOM",tag,flush=True)
            continue
        print("DONE",tag,flush=True)


def expand_design(auth=False):
    pair=("serial","parallel") if auth else ("base","expand")
    for rep in (0,1):
        for g in ((2,4) if rep==0 else (4,2)):
            for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
                order=pair if (i+rep+g//2)%2==0 else reversed(pair)
                for mode in order:yield f"c{rep}-g{g}-r{row}-{h}-{mode}",row,h,"host-q8x2",g,True


def slab_design():
    modes=("parallel","paced","overlap")
    for rep in (0,1):
        for g in ((2,4) if not rep else (4,2)):
            for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
                offset=(g//2+i)%3
                order=modes[offset:]+modes[:offset]
                for mode in (order if not rep else reversed(order)):
                    yield f"l{rep}-g{g}-r{row}-{h}-{mode}",row,h,"host-q8x2",g,True


def copy_design():
    for tag,row,h,arm,g,head in expand_design(auth=True):
        mode="plain" if tag.endswith("-serial") else "trace"
        yield "p"+tag[1:].rsplit("-",1)[0]+"-"+mode,row,h,arm,g,head


def attest_design(budgets):
    for tag,row,h,arm,g,head in expand_design(auth=True):
        if g in budgets:
            mode="parallel" if tag.endswith("-serial") else "attested"
            yield "a"+tag[1:].rsplit("-",1)[0]+"-"+mode,row,h,arm,g,head


def gate_design(staging=False,island=False):
    modes=("base","split","rows") if island else ("base","size","keep") if staging else ("base","share","pair")
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            order=modes[i:]+modes[:i]
            for m in (order if rep==0 else reversed(order)):
                yield f"{'i' if island else 't' if staging else 'g'}{rep}-g4-r{row}-{h}-{m}",row,h,"host-q8x2",4,True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("parent","study","previous","original","lib","kernel","host","llama_lib"):p.add_argument(n,type=Path)
    p.add_argument("sha");p.add_argument("hidden",nargs=3,type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--correction",action="store_true")
    group.add_argument("--heads",action="store_true")
    group.add_argument("--stalls",action="store_true")
    group.add_argument("--windows",action="store_true")
    group.add_argument("--qkv",action="store_true")
    group.add_argument("--rows",action="store_true")
    group.add_argument("--placement",action="store_true")
    group.add_argument("--cold",choices=("profile","timing"))
    group.add_argument("--expand-lib",type=Path);p.add_argument("--expand-sha")
    p.add_argument("--pair-lib",type=Path);p.add_argument("--pair-sha")
    p.add_argument("--stage-study",action="store_true")
    p.add_argument("--island-study",type=Path,metavar="SEALED_ROW_LIBRARY")
    p.add_argument("--auth-parent",type=Path,metavar="QUALIFIED_EXPANSION_STUDY")
    p.add_argument("--stripe-parent",type=Path,metavar="QUALIFIED_AUTH_STUDY")
    p.add_argument("--slab-parent",type=Path,metavar="QUALIFIED_AUTH_STUDY")
    p.add_argument("--copy-study",action="store_true",help="with --slab-parent: trace vs plain whole-frame reads")
    p.add_argument("--attest-study",type=Path,metavar="PINNED_CPU_SCREEN")
    p.add_argument("--resume-after");p.add_argument("--resume-unit");launch(p.parse_args())
