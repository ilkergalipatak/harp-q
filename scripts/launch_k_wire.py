"""Eight fresh user-observed requests under the same host ceiling; WSL cannot enforce total-client VRAM."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from audit_original_k_requests import PRIMARY
from audit_k_tail import GGUF
from harpq.integrity import sha256_file
from harpq.k_requests import PANEL,WIRE,KERNEL
from harpq.lazy_experts import bound_bytes
from launch_k_host import SEAL

LONG_WIRE="013c77122d7cc605ffeed49b1956c4ef361f42fa9fb80a7284b478f4c0b41d2d"
CURVE_PARENT="5a89627edc834e7883e29ec124fb416dce8a894ebe26d419f8f89f21a3a8ca45"
from harpq.k_stripe import PARENT as AUTH_PRIMARY
AUTH_SHORT="db62053a48750a35b8160214768d42ca77641befcad2e30ff19a777e3bcaac78"
ATTEST_PRIMARY="3c161d1fadb1686ffc3c38b6b3afd92938ee49aad39e543ba3395a1245b61420"


def attest_budgets(receipt,sha):
    from screen_k_attest import SCREEN,TABLE
    if any(receipt.get(k)!=v for k,v in (("parent",AUTH_PRIMARY),("seal",SEAL),("screen",SCREEN),
                                           ("table",TABLE),("expand_kernel",sha))):
        return set()
    return {int(g) for g,v in receipt["summary"].items() if g in ("2","4")
            and v["contrasts"]["parallel:attested"]["passed"] is True}


def auth_curve_qualified(proof):
    clock=proof["summary"]["2"]["clock"]
    return (proof["primary"]==AUTH_PRIMARY and proof["fixture"]==SEAL and clock["passed"] is True
            and clock["gain"]>=.10 and len(clock["pairs"])==4 and min(clock["pairs"])>0)


def curve_qualified(proof):
    s=proof["summary"]
    return (proof["primary"]==KEEP_PARENT and proof["fixture"]==SEAL and s["warm_pass"] is True
            and len(s["pairs"])==8 and min(s["pairs"])>0)

HEAD_PRIMARY="ed81a8c873c8348a0870690d5baf33225df3eb23103e9268f7e573a090dc7034"
CORRECTED_HOST="d6d52f8c1e0cd06bd35d7a759730bfc7576b0dc23233edec98b5c160a76d2076"
KEEP_PARENT="7ef618df41740016b70a3d25b5ed0a72d4c03eeed17aab1a49987819ee32ed6e"
KEEP_RECEIPT="c1ab0e966ad37693f7676d0edccfbf27e7a24baae20972d170537902c2d7d2b3"


def keep_qualified(receipt,sha):
    return (receipt.get("parent")==KEEP_PARENT and receipt.get("expand")==sha and
            len(receipt["cases"])==12 and receipt["summary"]["base:keep"]["passed"] is True)


def expand_qualified(receipt,sha):
    return (receipt.get("expand_kernel")==sha and len(receipt["cases"])==16 and
            all(receipt["summary"][g]["contrasts"]["base:expand"]["passed"] is True for g in ("2","4")))


def auth_budgets(receipt,sha):
    if (receipt.get("native_parent")!=KEEP_PARENT or receipt.get("fixture")!=SEAL or
            receipt.get("expand_kernel")!=sha or len(receipt["cases"])!=16):return set()
    return {g for g in (2,4) if receipt["summary"][str(g)]["contrasts"]["serial:parallel"]["passed"] is True}


def window_qualified(receipt):
    return receipt["primary"]==HEAD_PRIMARY and receipt["summary"]["diagnostic_pass"] is True


def layout_qualified(receipt):
    return receipt["head"]==HEAD_PRIMARY and receipt["summary"]["base-layout"]["passed"] is True


def design():
    for rep in (0,1):
        for i,(row,history) in enumerate(((0,"common"),(2,"own"))):
            for arm in (("packet","q4") if (rep+i)%2==0 else ("q4","packet")):
                yield f"w{rep}-r{row}-{history}-{arm}",row,history,arm


def head_pairs():
    for rep in (0,1):
        for g in ((2,4) if rep==0 else (4,2)):
            for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
                for arm in (("packet","q4") if (rep+i+g//2)%2==0 else ("q4","packet")):
                    yield f"w{rep}-g{g}-r{row}-{h}-{arm}",row,h,arm,g


def spin_pairs():
    modes=(("packet","default"),("q4","zero"),("q4","default"),("packet","zero"))
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            order=modes[2*i:]+modes[:2*i]
            for arm,policy in (order if rep==0 else reversed(order)):
                yield f"w{rep}-g4-r{row}-{h}-{arm}-{policy}",row,h,arm,4


def replicate_pairs(auth_curve=False):
    a,b=(1,3) if auth_curve else (0,2)
    cells=((a,"common"),(b,"own"),(b,"common"),(a,"own"))
    for rep in (0,1):
        for row,h in (cells if rep==0 else reversed(cells)):
            i=cells.index((row,h))
            for arm in (("packet","q4") if (rep+i)%2==0 else ("q4","packet")):
                yield f"v{rep}-g2-r{row}-{h}-{arm}",row,h,arm,2


def launch(a):
    x,r=a.study,a.parent;src=x/"wire-src";prev=a.head_fixture or x;panel=prev/"panel/ids.npy"
    primary=json.loads(bound_bytes((a.auth_curve or a.rep2 or a.spin_parent or x)/"audit.json",a.sha,1<<20))
    long_run=bool(a.auth_curve or a.curve_from)
    if a.auth_curve:
        short=json.loads(bound_bytes(a.auth_curve/"wire-audit.json",AUTH_SHORT,1<<20))
        if (not a.expand_lib or not a.head_fixture or a.sha!=AUTH_PRIMARY or a.curve_from or
            not auth_curve_qualified(short) or 2 not in auth_budgets(primary,sha256_file(a.expand_lib))):
            raise ValueError("requires sealed parallel first-read short comparison")
    if a.rep2 and (a.sha!=KEEP_PARENT or not a.head_fixture or not a.expand_lib):
        raise ValueError("replication needs the frozen 2 GiB path")
    if a.curve_from and (not a.rep2 or not curve_qualified(json.loads(bound_bytes(a.curve_from/"audit.json",CURVE_PARENT,1<<20)))):
        raise ValueError("48-token comparison needs the sealed short replication")
    if a.spin_parent and not a.expand_lib:raise ValueError("worker policy needs the verified ungrouped expansion")
    if a.attest:
        from screen_k_attest import TABLE
        budgets=attest_budgets(primary,sha256_file(a.expand_lib)) if a.expand_lib else set()
        eligible=(a.sha==ATTEST_PRIMARY and a.head_fixture and budgets and not long_run
                  and sha256_file(x/"fixture.hqat")==TABLE)
    elif a.native_auth or a.auth_curve:
        budgets=auth_budgets(primary,sha256_file(a.expand_lib)) if a.expand_lib else set()
        eligible=a.head_fixture and budgets
    elif a.keep:
        eligible=(not a.spin_parent and a.head_fixture and a.expand_lib and a.sha==KEEP_RECEIPT and
                  keep_qualified(primary,sha256_file(a.expand_lib)))
    elif a.expand_lib:
        eligible=a.head_fixture is not None and expand_qualified(primary,sha256_file(a.expand_lib))
    elif a.layout:
        eligible=a.head_fixture is not None and layout_qualified(primary)
    elif a.window:
        eligible=a.head_fixture is not None and window_qualified(primary)
    else:
        eligible=(primary["primary"]==PRIMARY and (all(primary["summary"][g]["combined"]["reference"] and
                  primary["summary"][g]["head"]["parity"] for g in ("2","4"))
                  if a.head_fixture else primary["summary"]["4"]["passed"]))
    if a.head_fixture:
        host_sha=CORRECTED_HOST if a.expand_lib else primary["host_sha"]
        if not a.host or sha256_file(a.host)!=host_sha:raise ValueError("host binary changed")
    if (not eligible or
            [sha256_file(f) for f in (a.kernel,a.gguf,a.wire,panel)]!=[KERNEL,GGUF,LONG_WIRE if long_run else WIRE,PANEL]):
        raise ValueError("unqualified model, packet path or control")
    cert=a.packs.parent/"out/certify/result.json"
    fixture=prev/"wire-weights";seal=sha256_file(fixture/"seal.json")
    if (a.auth_curve or a.attest) and seal!=SEAL:raise ValueError("wrong private fixture")
    for tag,row,h,arm,g in (replicate_pairs(bool(a.auth_curve)) if a.rep2 or a.auth_curve else spin_pairs() if a.spin_parent else head_pairs() if a.head_fixture else ((*t,4) for t in design())):
        if (a.native_auth or a.attest) and g not in budgets:continue
        if a.keep and g!=4:continue
        if a.window and g!=2:continue
        if a.layout and g!=4:continue
        d=x/"wire"/tag;d.mkdir(parents=True,mode=0o700)
        allowed=[Path(sys.prefix),r/"lib",src,panel,fixture/"seal.json",fixture/arm]
        if arm=="packet":
            allowed += [a.lib,a.kernel,cert]
            out=d/"packet";out.mkdir(mode=0o700)
            cmd=[sys.executable,"-u","scripts/run_k_request.py",r,fixture/arm,cert,panel,a.lib,out,a.kernel,
                 *a.hidden,"--gib",str(g),"--row",str(row),"--arm","host-q8x2" if a.head_fixture else "pair",
                 "--fresh-history",h,"--wire"]
            if long_run:cmd+=["--curve48"]
            if a.head_fixture:
                allowed.extend([a.host,a.llama_lib])
                cmd+=["--host-lib",a.host,"--host-sha",host_sha,"--fused-head"]
                if a.expand_lib:
                    allowed.append(a.expand_lib)
                    cmd+=["--window" if g==2 else "--attention-layout","--expand-lib",a.expand_lib,
                          "--expand-sha",primary["expand"] if a.keep else primary["expand_kernel"]]
                    if a.keep:cmd+=["--stage-budget","keep"]
                    if a.native_auth or a.auth_curve or a.attest:cmd+=["--native-auth","parallel"]
                    if a.attest:
                        allowed.append(x/"fixture.hqat")
                        cmd+=["--attestation",x/"fixture.hqat",TABLE]
                if a.window:cmd.append("--window")
                if a.layout:cmd.append("--attention-layout")
        else:
            allowed += [a.wire,a.llama_lib]
            cmd=[a.wire,fixture/arm/"model.gguf","14","16","0","--wire-"+h]
        scope=["systemd-run","--user","--quiet","--scope","-p",f"MemoryMax={g}G","-p","MemorySwapMax=0","--",
               "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        for p in allowed:scope+=["--ro-bind",p,p]
        for p in (d,x/"tmp",Path.home()/".cache/harpq-gpu-locks"):scope+=["--bind",p,p]
        scope+=["--chdir",src,"--",sys.executable,"-u","scripts/measure_anchor_wire.py"]
        if a.head_fixture:scope+=["--client-io"]
        if a.spin_parent:scope+=["--spin",tag.rsplit("-",1)[1]]
        if a.keep or a.rep2 or a.native_auth or a.auth_curve or a.attest:scope+=["--spin","default"]
        scope+=["--k-fixture",fixture,seal,panel,PANEL,str(row),"48" if long_run else "8",h,str(g),d/"stream",*cmd]
        print("START",tag,flush=True)
        with (d/"log").open("x") as f:
            proc=subprocess.run(scope,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=not a.auth_curve,timeout=240)
        if proc.returncode:
            print("FAILED",tag,proc.returncode,flush=True)
            continue
        print("DONE",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("parent","study","packs","lib","kernel","gguf","wire","llama_lib"):p.add_argument(n,type=Path)
    p.add_argument("sha");p.add_argument("hidden",nargs=3,type=Path)
    group=p.add_mutually_exclusive_group();group.add_argument("--window",action="store_true")
    group.add_argument("--layout",action="store_true")
    group.add_argument("--expand-lib",type=Path)
    p.add_argument("--head-fixture",type=Path);p.add_argument("--host",type=Path)
    sub=p.add_mutually_exclusive_group();sub.add_argument("--spin-parent",type=Path)
    sub.add_argument("--keep",action="store_true");sub.add_argument("--rep2",type=Path)
    sub.add_argument("--native-auth",action="store_true")
    sub.add_argument("--attest",action="store_true",help="only internally qualified HQAT budgets")
    sub.add_argument("--auth-curve",type=Path,metavar="QUALIFIED_SHORT_AUTH_STUDY")
    p.add_argument("--curve-from",type=Path)
    launch(p.parse_args())
