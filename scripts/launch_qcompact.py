"""Serial isolated CUDA workers: expose only scored prefixes; no original shards."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.qcompact import CELLS
from harpq.qresident import ARMS
from harpq.qlang import depth
from qcompact_oracle import MANIFEST

def launch(a):
    teacher=a.mode=="teacher64";prefix_only=getattr(a,"oracle_prefix_only",False)
    witness=getattr(a,"selector_witness",False)
    clamp=getattr(a,"page_clamp",False)
    sentinels=getattr(a,"sentinel_rows",False)
    block=getattr(a,'causal_block64',False)
    replay=getattr(a,'layer_replay',False)
    qual=getattr(a,'qualified_layer_replay',None)
    cohort=getattr(a,'quality_first_slice',None)
    fixed=getattr(a,'physical_fixed_bands',None)
    if fixed and not cohort:raise ValueError('fixed controls require the registered first slice')
    if cohort:
        if not teacher or not replay or any((sentinels,block,qual,clamp,witness,prefix_only)):
            raise ValueError('registered physical slice only; cannot combine controls')
        from harpq.physical_cohort import EIGHT,jobs as slice_jobs,identities,input_view,panel
        from harpq.layer_replay import verify_replication_env
        verify_replication_env(os.environ)
        eight=json.loads(bound_bytes(cohort,EIGHT,65536))
        if not eight['online_exact'] or len(eight['periods'])!=8:raise ValueError('unqualified scorer')
        cohort_ids={k:panel(path,k) for k,path in zip(('wiki','play'),a.quality_panels,strict=True)}
        identities(cohort_ids)
        if fixed:
            from harpq.fixed_band_slot import DYNAMIC,cases
            dynamic=json.loads(bound_bytes(cohort.parent.parent/'quality-slice-v1/result.json',DYNAMIC,1<<16))
            if not dynamic['pilot_fidelity']:raise ValueError('unqualified dynamic comparator')
    if bool(qual)!=(replay and sentinels):raise ValueError('eight replay histories require the qualified six-scope report')
    if qual:
        from harpq.layer_replay import require_exact_qualification,verify_replication_env
        verify_replication_env(os.environ)
        require_exact_qualification(json.loads(bound_bytes(Path(qual[0]),qual[1],131072)))
    if replay and block:raise ValueError('exclusive teacher schedules')
    if (block or replay) and (not teacher or prefix_only or witness or clamp or block and sentinels):
        raise ValueError('block64 is a separate unaided teacher study')
    if sentinels and (not teacher or clamp or prefix_only or witness):raise ValueError("autonomous sentinels only")
    if clamp and (not teacher or prefix_only or witness):raise ValueError("isolated teacher64 clamp only")
    if witness and not teacher:raise ValueError("selector diagnostic requires teacher64")
    if prefix_only and not teacher:raise ValueError("prefix-only is a teacher64 oracle diagnostic")
    down=a.mode=="down-free4"
    free=a.mode in ("free16","down-free4")
    downroot=getattr(a,'down_study',None)
    downrank=getattr(a,'mc1_rank_witness',False)
    live=getattr(a,'mc1_live_rows',False)
    mid=getattr(a,'mc1_midpoint',False)
    selector=getattr(a,'mc1_selector',None)
    selector_clock=getattr(a,'mc1_selector_clock',None)
    quarters=getattr(a,'mc1_quarters',False)
    quarter_clock=getattr(a,'mc1_quarter_clock',None)
    quarter_probe=getattr(a,'mc1_quarter_probe',False)
    layer20=getattr(a,'mc1_layer20',False)
    deploy=getattr(a,'mc1_deployment32',None)
    expansion=getattr(a,'mc1_decode_panel',None)
    if expansion and getattr(a,'mc1_decode_sentinel',False):raise ValueError('choose one decode phase')
    history=getattr(a,'mc1_decode_sentinel',False) or bool(expansion)
    if history and (not quarters or deploy or quarter_probe or quarter_clock or layer20):
        raise ValueError('isolated MC1 sequential decode qualification required')
    admission_pin=getattr(a,'deployment_sentinel_ledger',None)
    if bool(admission_pin)!=(deploy=='panel') or (deploy and (not quarters or quarter_probe or quarter_clock)):
        raise ValueError('separate natural deployment study with mandatory sentinel')
    if layer20 and not quarter_probe:raise ValueError('requires the registered quarter probe')
    if quarter_probe and (not quarters or quarter_clock):
        raise ValueError('quarter capture cannot run as a clock')
    if quarter_clock and not quarters:raise ValueError('quarter clocks require the registered eight prompts')
    if quarters:
        from harpq.mc1_quarter import cases,files
        from harpq.layer_replay import verify_replication_env
        from harpq.mc1_physical_selector import QUALITY as SELECT_QUALITY
        if (not down or not downroot or not a.quality_panels or any((mid,selector,selector_clock,
                a.two_ready,live,downrank,a.delay_second,a.mixed_position))):
            raise ValueError('separate eight-prompt MC1 qualification only')
        verify_replication_env(os.environ)
        external=downroot/'static-mc1-v1/external-v1'
        legacy=json.loads(bound_bytes(external/'physical-v1/verified.json',
            'dfc2451b373c92e2715c8a8ae3f5abfefd44bafae31475c8a7df64369ebe9e3a',65536))
        if not (legacy['qualified'] and json.loads(bound_bytes(external/'verified.json',SELECT_QUALITY,65536))['quality_gate']):
            raise ValueError('unqualified selector weights')
        quarter_prompts=files(*a.quality_panels)
        quarter_jobs={t:(row,key,arm,role) for t,g,row,key,arm,role in cases()}
        if history:
            from harpq.mc1_decode_history import CASES,LONG,PHYSICAL,remaining,study_inputs
            from harpq.mc1_deployment32 import tapes
            root=external/'physical-v1/quarters-v1/deployment32-v1'
            prior=json.loads(bound_bytes(root/'verified.json',PHYSICAL,1<<20))
            long=json.loads(bound_bytes(root/'long-reference-v1/verified.json',LONG,1<<20))
            if long['physical']!=PHYSICAL or prior['targets']!=1024:raise ValueError('unqualified history parents')
            data=tapes(*a.quality_panels)
            roster=CASES
            if expansion:
                from audit_mc1_decode_history import audit
                first=root/'history64-v2';proof=json.loads(bound_bytes(first/'verified.json',expansion,1<<20))
                if not proof['qualification'] or proof!=audit(first,root,root/'long-reference-v1',downroot/'external-v1',
                        a.quality_panels[0].parents[1],root.parent,downroot/'replicate-midpoint-v1',proof['receipts']):
                    raise ValueError('decode expansion requires exact replay of both sentinels')
                roster=remaining()
            quarter_jobs={t:(i,k,'dynamic-retain','physical') for t,k,i in roster}
            histories={(k,i):study_inputs(data[k][i]) for _,k,i in roster}
        if deploy:
            from harpq.mc1_deployment32 import cases as deploy_cases,tapes
            data=tapes(*a.quality_panels)
            if deploy=='panel':
                from audit_mc1_deployment32 import sentinel
                s=sentinel(a.study,external/'physical-v1/quarters-v1',downroot/'replicate-midpoint-v1',
                           a.quality_panels[0].parents[1],admission_pin)
                if not s['exact']:raise ValueError('short-worker qualification failed')
            quarter_jobs={t:(row,key,'dynamic-retain','physical') for t,key,row in deploy_cases(deploy)}
            quarter_prompts={(k,row):data[k][row,:16].tolist() for _,k,row in deploy_cases(deploy)}
        if quarter_probe:
            from harpq.mc1_quarter_probe import DENSE,PHYSICAL,PREFIX
            old=json.loads(bound_bytes(external/'physical-v1/quarters-v1/prefix-12/verified.json',PREFIX,1<<20))
            if old['periods'][PHYSICAL]['oracle']['flips']!=[[8,20,8],[8,21,8]]:
                raise ValueError('wrong quarter set-exchange witness parent')
            quarter_jobs={t:quarter_jobs[t] for t in (DENSE,PHYSICAL)}
            if layer20:
                from harpq.mc1_layer20_intervention import ARMS,PARENT
                proof=json.loads(bound_bytes(external/'physical-v1/quarters-v1/cutoff-probe-v1/gpu-report.json',PARENT,1<<20))
                if proof['sites']['t8l20']['bands_dense_physical']!=[172,81]:
                    raise ValueError('wrong natural intervention parent')
                quarter_jobs={f'g2-{arm}-play':quarter_jobs[PHYSICAL] for arm in ARMS}
        if quarter_clock:
            from audit_mc1_quarter import audit
            from harpq.mc1_quarter_clock import schedule as quarter_schedule
            root=external/'physical-v1/quarters-v1'
            proof=json.loads(bound_bytes(root/'verified.json',quarter_clock,1<<20))
            if (not proof['eligible_pairs'] or proof!=audit(root,downroot/'replicate-midpoint-v1',
                    a.quality_panels[0].parents[1],a.lang,proof['ledger'])):
                raise ValueError('quarter clocks need a complete reproduced qualification')
            quarter_jobs={t:(row,key,arm,'physical') for t,g,key,row,arm in quarter_schedule(proof['eligible_pairs'])}
    if selector or selector_clock:
        from harpq.mc1_physical_selector import QUALITY as SELECT_QUALITY, SCREEN, policy
        from harpq.layer_replay import verify_replication_env
        if selector:policy(selector)
        verify_replication_env(os.environ)
        if not (mid and down and downroot) or any((a.two_ready,live,downrank,fixed,a.delay_second,a.mixed_position)):
            raise ValueError('registered single-request midpoint selector study only')
        qualified=downroot/'static-mc1-v1/external-v1'
        if (not json.loads(bound_bytes(qualified/'verified.json',SELECT_QUALITY,65536))['quality_gate']
                or not json.loads(bound_bytes(qualified/'slot-extents.json',SCREEN,65536))['modeled']):
            raise ValueError('selector not admitted')
        if selector_clock:
            from audit_mc1_physical_selector import report
            from harpq.mc1_selector_clock import schedule as clock_schedule
            phys=qualified/'physical-v1'
            previous=json.loads(bound_bytes(phys/'verified.json',selector_clock,1<<20))
            if (selector or not previous['qualified'] or previous!=report(phys,previous['ledger'],downroot,
                    qualified,a.quality_panels[0].parents[1],a.lang)):
                raise ValueError('physical selector not qualified for clocks')
            clock_cases={tag:arm for tag,_,_,arm in clock_schedule()}
    delayed=getattr(a,'delay_second',False)
    mixed=getattr(a,'mixed_position',False)
    if mixed and not (delayed and mid and down and a.two_ready in ('qualify','clock')):
        raise ValueError('mixed positions require a registered delayed MC1 study')
    if delayed and not (down and mid and a.two_ready in ('qualify','clock')):
        raise ValueError('delayed release requires the registered MC1 midpoint pair')
    if mid and (not down or live or downrank or not a.quality_panels):
        raise ValueError('midpoint replication requires unmixed down-free4 mode')
    if live and (not down or downrank):raise ValueError('time-aligned MC1 diagnostic is separate from capture')
    if downrank and not down:raise ValueError('MC1 witness requires the down-only worker')
    if down!=bool(downroot):raise ValueError('down-free4 requires its qualified study')
    if down:
        from harpq.down_generation import PACK,FUSED,DOWNS,dispatch_name
        from audit_down_cell_fused import QUALITY
        gate='211aba92d9d74ca18d00804e0b8245893d74fc4c810f425c92e23f43998cd8f4'
        downlib=downroot/'fused-v1/build/native/cuda/libharpq_mistral_cell_fused.so'
        if mid:
            from harpq.down_generation import midpoint_files
            parent=json.loads(bound_bytes(downroot/'full-free4-v1/issued-v1/verified.json',
                'e92552eeab91f4884001164c542178ddf74c1a9bf97e780a1eddbb2c589850ca',65536))
            if parent['primary_passed'] is not False:raise ValueError('wrong replication parent')
            mid_pair=midpoint_files(*a.quality_panels)
        if live:
            probe=json.loads(bound_bytes(downroot/'full-free4-v1/rank-v1/verified.json',
                'db245605cc2792d67b885c00638d94d6b7ce0fb063c01f468b820a2e48283f29',65536))
            if set(probe['sites'])!={'t0l20','t1l20'}:raise ValueError('unbound time-aligned study')
        if downrank:
            original=json.loads(bound_bytes(downroot/'full-free4-v1/verified.json',
                '2a3da8b48fceda6650d750ac4fde7a6746353ec7f65cd787732722ccc3ee6a4c',65536))
            if original['passed'] or original['periods']['g2-physical-wiki']['ordered_differences']!=[[0,20]]:
                raise ValueError('wrong MC1 rank diagnostic parent')
        if a.two_ready and (not mid or a.systems_history or
                (a.two_ready=='clock' and not delayed) or bool(a.pair_gate)!=(a.two_ready=='clock')):
            raise ValueError('MC1 clock requires its qualified delayed midpoint experiment')
        if (not json.loads(bound_bytes(downroot/'external-v1/verified.json',QUALITY,65536))['advance']
                or json.loads(bound_bytes(downroot/'fused-v1/verified.json',gate,65536))['pack']!=PACK
                or sha256_file(downlib)!=FUSED or sha256_file(downroot/'pack/manifest.json')!=PACK
                or any((a.systems_replication,a.free_rank_witness,a.cold_fixture))):
            raise ValueError('incorrect qualification for down-only physical generation')
    pair=getattr(a,'two_ready',None)
    systems_history=getattr(a,'systems_history',None)
    if systems_history is not None and not pair:raise ValueError('systems history is for two-ready only')
    new_pair=None
    if getattr(a,'systems_replication',False):
        if not free or pair or not a.quality_panels or a.cold_fixture:
            raise ValueError("systems replication is an isolated single-request free16 run")
        from harpq.micro_generation import load_systems_pair
        new_pair=load_systems_pair(*a.quality_panels)
    if pair and (not free or a.cold_fixture or prefix_only):raise ValueError('two requests require registered free16')
    rank_witness=getattr(a,'free_rank_witness',False)
    if rank_witness and new_pair is None:raise ValueError('free rank capture needs the isolated systems pair')
    if pair:
        from harpq.layer_replay import verify_replication_env
        from harpq.two_ready import encode_pair,pair_reference,schedule
        verify_replication_env(os.environ)
        if not a.quality_panels:raise ValueError('two-ready requires its sealed panels')
        root=a.quality_panels[0].parents[1]
        if list(a.quality_panels)!=[root/'panels/ids.npy',root/'second-source-score-v1/panels/ids.npy']:
            raise ValueError('two-ready requires the two registered panel paths')
        if down:
            from harpq.down_generation import paired_controls
            _,_,prompts,prior=paired_controls(root,downroot)
            if delayed:
                from harpq.mc1_delayed import SCREEN
                q=json.loads(bound_bytes(downroot/'two-ready-mid-v1/delay-screen.json',SCREEN,65536))
                if not q['advance']:raise ValueError('offset-2 traffic screen not admitted')
                if mixed:
                    from harpq.mc1_mixed_position import SCREEN as MIXED_SCREEN
                    from screen_mc1_mixed_position import screen
                    study=downroot/'two-ready-mid-v1/clock-late-v1'
                    evidence=json.loads(bound_bytes(study/'mixed-screen.json',MIXED_SCREEN,1<<20))
                    if not evidence['advance'] or evidence!=screen(root,study,downroot):
                        raise ValueError('mixed-position screen did not reproduce')
                    with (a.study/'mixed-screen.json').open('xb') as dest:
                        dest.write(bound_bytes(study/'mixed-screen.json',MIXED_SCREEN,1<<20))
        else:_,_,prompts,prior=pair_reference(root,systems_history)
        pair_prompts=[prompts[k] for k in ('wiki','play')]
        if pair=='clock':
            if not a.pair_gate:raise ValueError('two-ready clock requires qualified result')
            path,pin=a.pair_gate
            if mixed:
                from audit_two_ready import admit_mixed_clock
                admit_mixed_clock(root,downroot,Path(path),pin)
            elif down:
                from audit_two_ready import admit_delayed_clock
                admit_delayed_clock(root,downroot,Path(path),pin)
            else:
                from harpq.two_ready import require_qualification
                require_qualification(json.loads(bound_bytes(Path(path),pin,1<<20)),prior=prior)
    if (teacher or free)!=bool(getattr(a,"quality_panels",None)):raise ValueError("sealed panels required for teacher64/free16 only")
    client=a.mode in ("layer-client-identity","layer-client-cap")
    fixture=a.cold_fixture
    paired_native=a.mode=='layer-client-cap' and fixture is not None
    if bool(a.native_profile)!=paired_native:
        raise ValueError('native cold admission requires the registered profile and its SHA-256')
    if (fixture is None)!=(a.cold_seal is None) or fixture is not None and not client:
        raise ValueError("cold fixture and pinned seal are only valid together on a client run")
    wire=client or teacher or free or a.mode in ("prompt-wire","layer-prefill","layer-clock")
    if client:
        import re
        if a.client_library is None or not a.client_library.is_absolute() or not re.fullmatch('[0-9a-f]{64}',a.client_sha256 or ''):
            raise ValueError("provide the absolute live-client library and its registered SHA-256")
        if sha256_file(a.client_library)!=a.client_sha256:raise ValueError("wrong client library")
        if a.mode=="layer-client-cap":
            import platform
            from harpq.anchor_mps import native_only
            native_only(platform.system(),platform.release())
    src=a.study/"src";group=a.swap/"grouped";maps=a.lang/"fit/maps.npz";fit=a.swap/"probe/result.json"
    panels=[a.swap/"panels"/(k+".npy") for k in ("wiki","play")]
    locks=Path.home()/".cache/harpq-gpu-locks";mats=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    jobs=[(a.mode,None,None,0)] if a.mode in ("oracle","band-oracle") else [
        (f"{j}-{b}-{m}",b,m,j) for j,lst in enumerate((CELLS,CELLS[::-1])) for b,m in lst]
    if a.mode=="residency":
        jobs=[(f"{j}-{b}-{p}-{m}",b,m,j,p) for j,order in enumerate((ARMS,ARMS[::-1])) for b,p,m in order]
    elif a.mode=="small-band":
        from harpq.qsmall import jobs as small_band_jobs
        jobs=small_band_jobs()
    elif a.mode=="host-admission":
        from harpq.qsmall import admission_periods
        jobs=[(f"g{g}-r{j}-eight-exact","small","scan",j,"row") for g,j in admission_periods()]
    elif a.mode=="layer-clock":
        from harpq.micro_prefill import clock_jobs
        jobs=[(f"g{g}-r{rep}-{arm}-{key}","small","scan",rep,"row") for rep,g,arm,key in clock_jobs()]
    elif client:
        jobs=[(f"g{g}-client-wiki","small","scan",0,"row") for g in (2,4)]
    elif cohort:
        jobs=[(f'g{g}-{fixed or "slice"}{i:03d}-{k}',"small","scan",0,"row")
              for g,k,i in (cases(fixed) if fixed else slice_jobs())]
    elif replay and sentinels:
        from harpq.layer_replay import replication_jobs
        jobs=[(f'g4-replay{row:03d}-{key}',"small","scan",0,"row") for key,row in replication_jobs()]
    elif block or replay:
        from harpq.micro_teacher import block_jobs
        jobs=[(f'g{g}-{"reverse" if rev else "block"}-{k}',"small","scan",0,"row") for g,k,rev in block_jobs()]
    elif sentinels:
        from harpq.micro_teacher import sentinel_jobs
        jobs=[(f'g4-{role}{row:03d}-{key}',None,None,0,None) if role=='dense' else
              (f'g4-{role}{row:03d}-{key}',"small","scan",0,"row") for key,row,role in sentinel_jobs()]
    elif clamp:
        from harpq.page_clamp import JOBS
        jobs=[(f'g2-{arm}-{key}',"small","scan",0,"row") for arm,key in JOBS]
    elif pair:
        jobs=[(f'g{g}-p{j}-{arm}',"small","scan",int(rev),"row") for j,(g,arm,rev) in enumerate(schedule(pair=='clock' or mixed))]
    elif wire:
        jobs=[(f"g4-oracle-{key}",None,None,0,None) for key in ("wiki","play") if teacher or free or a.mode=="prompt-wire"]
        if not prefix_only:
            jobs += [(f"g{g}-physical-{k}","small","scan",0,"row") for g,k in
                     ((2,"wiki"),(4,"play"),(4,"wiki"),(2,"play"))]
    elif a.mode=="capture-down":jobs=[("capture","large","scan",0,"row")]
    elif a.mode in ("host-full","scan-clock","scan-ahead","scan-queue","queue-serial","band-clock","band-scan"):
        prefix,arms={"host-full":("full",("gpu","host")), "scan-clock":("scan",("original","probe")),
                     "scan-ahead":("look",("original","ahead")),"scan-queue":("queue",("ahead","exact")),
                     "queue-serial":("same",("serial","exact")),"band-clock":("band",("single-exact","eight-exact")),
                     "band-scan":("versus",("scan-ahead","eight-exact"))}[a.mode]
        jobs=[(f"{prefix}-{j}-{path}","large","scan",j,"row") for j,order in
              enumerate((arms,arms[::-1])) for path in order]
    else:jobs=[(*v,None) for v in jobs]
    if selector_clock:jobs=[(tag,'small','scan',0,'row') for tag in clock_cases]
    if quarters:
        jobs=[(t,None,None,0,None) if role=='oracle' else (t,'small','scan',0,'row')
              for t,(_,_,_,role) in quarter_jobs.items()]
    for tag,b,m,j,placement in jobs:
        if quarters:
            qrow,qkey,arm,role=quarter_jobs[tag]
            selector=(arm if role=='physical' else ('fixed-reload' if arm=='fixed-retain' else None))
        if selector_clock:selector=clock_cases[tag]
        if selector and selector!='fixed-reload' and b is None:continue
        if live and b is not None:continue
        if downrank and tag not in ('g4-oracle-wiki','g2-physical-wiki'):continue
        if rank_witness and tag not in ('g4-oracle-play','g2-physical-play'):continue
        if witness and tag.startswith('g4-physical-'):continue  # budgets already matched bit-for-bit
        out=a.study/tag
        resume=a.mode in ("host-full","scan-clock","scan-ahead","scan-queue","queue-serial","band-clock","band-scan","small-band")
        if resume and (out/"result.json").exists():continue
        out.mkdir(mode=0o700,exist_ok=resume);tmp=out/"tmp";tmp.mkdir(mode=0o700,exist_ok=resume)
        paths=[src,Path(sys.prefix),a.parent/"lib",a.crc,a.shared,maps,fit,a.packs/"manifest.json"]
        if clamp:
            _,arm,key=tag.split('-');plan=a.study/(key+'.bands');paths.append(plan)
        if not wire:paths.extend(panels)
        opts=[]
        if down:
            opts.extend(('--ro-bind',downroot/'pack/manifest.json',a.packs/'mc1.json'))
            if b is not None:paths.append(downlib)
        if b is not None:
            paths.extend([a.kernel,group])
        for n in mats:
            up=n.endswith(".up_proj");steps=2 if up and b is not None else depth(n,"full")
            if n.endswith(".down_proj") and int(n.split(".")[2]) in (1,24,29,30):steps=4
            for s in range(steps):
                dst=a.packs/(n+"."+str(s))
                if down and n in DOWNS:
                    leaf=dispatch_name(n)+'.'+str(s)
                    opts.extend(('--ro-bind',downroot/'pack'/leaf,a.packs/leaf))
                elif up and b is not None:opts.extend(("--ro-bind",group/dst.name,dst))
                else:paths.append(dst)
        admission=a.mode=="host-admission" or wire and b is not None
        host_gib=int(tag[1]) if admission or wire else 4
        cmd=["systemd-run","--user","--quiet","--scope","-p",f"MemoryMax={host_gib}G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
        if admission or wire:cmd.append("--unshare-net")
        if fixture is None:
            for p in paths:cmd.extend(("--ro-bind",p,p))
            cmd+=opts
        else:
            from harpq.micro_cold import candidate_files,visible_files
            if fixture!=fixture.resolve() or sha256_file(fixture/'seal.json')!=a.cold_seal:
                raise ValueError('unregistered private fixture')
            for p in (src,Path(sys.prefix),a.parent/'lib',a.crc,a.kernel,fixture):
                cmd+=['--ro-bind',p,p]
            # Original weight trees remain behind tmpfs. Also overlay grouped
            # base stages at their packs/ aliases consumed by the linear worker.
            views=visible_files(candidate_files(fixture),a.packs,a.shared,maps,fit,group,a.study/'rows.sha')
            for name,targets in views.items():
                for target in targets:cmd+=['--ro-bind',fixture/'model'/name,target]
        for p in (out,locks):cmd.extend(("--bind",p,p))
        base=[a.packs,a.shared,maps,fit,a.crc,*panels,out]
        argv=([("scripts/qlayer_oracle.py" if a.mode=="band-oracle" or wire else "scripts/qcompact_oracle.py"),*base] if b is None else
              ["scripts/qcompact_device.py",*base,group,a.kernel,b,m,str(j)])
        if placement:
            argv+=["--placement",placement]
            if placement=="row":
                row_index=a.study/"rows.sha"
                if fixture is None:cmd+=["--ro-bind",row_index,row_index]
                argv+=["--row-index",row_index]
        if a.mode=="capture-down":argv+=["--capture-down"]
        if resume:
            argv+=["--host-study"]
            if a.mode not in ("host-full","small-band") or tag.endswith("-host"):
                so=a.study/"host.so";cmd+=["--ro-bind",so,so];argv+=["--host-down",so]
            if tag.endswith("-probe"):argv+=["--page-probe"]
            if tag.endswith("-ahead"):argv+=["--ahead"]
            if tag.endswith("-serial"):argv+=["--serial-exact"]
            if tag.endswith("-exact"):
                lib=a.study/"leaf-queue.so";cmd+=["--ro-bind",lib,lib];argv+=["--leaf-queue",lib]
            if tag.endswith("-eight-exact"):argv+=["--micro"]
        if admission:
            lib=a.study/"leaf-queue.so";cmd+=["--ro-bind",lib,lib]
            argv+=["--host-study","--leaf-queue",lib,"--micro","--host-gib",str(host_gib)]
        if client:cmd+=["--ro-bind",a.client_library,a.client_library]
        if paired_native:
            profile_path=Path(a.native_profile[0])
            if not profile_path.is_absolute():raise ValueError('absolute native profile path required')
            cmd+=['--ro-bind',profile_path,profile_path]
        cmd+=["--chdir",src,"--"]
        if admission or wire:cmd+=["/usr/bin/python3","scripts/micro_scope.py",str(host_gib),out]
        stream={"stdin":subprocess.DEVNULL}
        if pair:
            arm=tag.rsplit('-',1)[1];cmd+=['--two-ready',arm];argv+=['--two-ready',arm]
            if down:argv+=['--mc1-down-kernel',downlib,'--own-wire','--layer-prefill']
            if delayed:
                argv+=['--delay-second']
                if mixed:argv+=['--mixed-position']
            elif pair=='qualify' and arm=='paired':argv+=['--pair-norm-probe']
            stream={'input':encode_pair(pair_prompts[::-1] if j else pair_prompts).encode('ascii')}
        elif history:
            argv+=['--teacher64','--layer-prefill','--mc1-down-kernel',downlib,'--mc1-selector',selector]
            cmd+=['--teacher64']
            stream={'input':' '.join(map(str,histories[qkey,qrow])).encode('ascii')}
        elif teacher:
            from harpq.micro_teacher import panel_row
            key=tag.rsplit("-",1)[1]
            row=int(tag.split('-')[1][-3:]) if sentinels or cohort else 0
            if cohort:
                ids=input_view(cohort_ids,host_gib,key,row);argv+=['--layer-replay']
                if fixed:argv+=['--physical-fixed-bands',fixed]
            else:ids=panel_row(a.quality_panels[("wiki","play").index(key)],key,row)
            if (block or replay) and not cohort:
                from harpq.micro_teacher import block_history
                ids=block_history(ids,'-reverse-' in tag);argv+=['--layer-replay' if replay else '--causal-block64']
            stream={"input":" ".join(map(str,ids[:64])).encode("ascii")}
            cmd+=["--teacher64"];argv+=["--teacher64"]
            if witness:argv+=["--selector-panel",key]
            if clamp:argv+=["--page-clamp",arm,key,plan]
            if prefix_only:argv+=["--prefix-only"]
            if b is not None:argv+=["--layer-prefill"]
        elif wire:
            from io import BytesIO
            import numpy as np
            from harpq.anchor_wire import encode_request
            from harpq.qswap import PINS
            key=tag.rsplit("-",1)[1]
            if free:
                if rank_witness:argv+=['--free-rank-witness']
                from harpq.micro_generation import registered_prompt
                if down:
                    from harpq.micro_teacher import first_row
                    if quarters:prompt=quarter_prompts[qkey,qrow]
                    else:prompt=mid_pair[key] if mid else first_row(a.quality_panels[("wiki","play").index(key)],key)[:16]
                    argv+=(['--mc1-down'] if b is None else ['--mc1-down-kernel',downlib,'--layer-prefill'])
                    if downrank:argv+=['--mc1-rank-witness']
                    if quarter_probe:argv+=['--mc1-quarter-probe']
                    if layer20:argv+=['--mc1-layer20',tag.split('-')[1]]
                    if live or ((mid or quarters) and b is None):argv+=['--mc1-live-rows']
                    if selector:argv+=['--mc1-selector',selector]
                else:
                    prompt=(registered_prompt(a.quality_panels[("wiki","play").index(key)],key)
                            if new_pair is None else new_pair[key])
                    if b is None:argv+=["--rolling-own"]
                    else:argv+=["--layer-prefill"]
            else:
                panel=a.swap/"panels"/(key+".npy")
                data=np.load(BytesIO(bound_bytes(panel,PINS[key],65536)),allow_pickle=False)
                prompt=data[0,:16].tolist()
            stream={"input":encode_request(prompt,1 if deploy else 16 if free and not down else 4,"own").encode("ascii")}
            if client:
                client_mode=a.mode.rsplit("-",1)[1]
                if paired_native:cmd+=["--native-cold-client",client_mode,a.client_library,a.client_sha256,
                                       fixture,a.cold_seal,*a.native_profile]
                elif fixture is None:cmd+=["--client",client_mode,a.client_library,a.client_sha256]
                else:cmd+=["--cold-client",client_mode,a.client_library,a.client_sha256,fixture,a.cold_seal]
                argv+=["--client-mode",client_mode,"--client-library",a.client_library]
            else:cmd+=["--wire"]
            argv+=["--own-wire"]
            if client or a.mode=="layer-prefill" or a.mode=="layer-clock" and "-layer-" in tag:argv+=["--layer-prefill"]
        cmd+=[sys.executable,"-u",*argv]
        with (out/"log").open("a" if resume else "x") as f:
            rc=subprocess.run(cmd,env=dict(os.environ,TMPDIR=str(tmp)),**stream,stdout=f,
                              stderr=subprocess.STDOUT,timeout=2700).returncode
        if rc and (client or teacher or free):raise RuntimeError(f"{tag} failed; retain original scope and receipts")
        if rc and (admission or wire):
            print(tag,"failed",rc,"see original log and scope receipts",flush=True);continue
        if rc:raise RuntimeError((out/"log").read_text()[-2200:])
        print(tag,sha256_file(out/"result.json"),flush=True)

if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("mode",choices=("oracle","clock","residency","capture-down","host-full","scan-clock","scan-ahead","scan-queue","queue-serial","band-oracle","band-clock","band-scan","small-band","host-admission","prompt-wire","layer-prefill","layer-clock","layer-client-identity","layer-client-cap","teacher64","free16","down-free4"))
    p.add_argument("--down-study",type=Path)
    p.add_argument("--mc1-rank-witness",action='store_true')
    p.add_argument("--mc1-live-rows",action='store_true')
    p.add_argument("--mc1-midpoint",action='store_true')
    p.add_argument("--mc1-quarters",action='store_true',help='separate eight-prompt selector qualification, no clocks')
    p.add_argument("--mc1-layer20",action='store_true',help='two untimed physical quarter-probe interventions')
    p.add_argument("--mc1-deployment32",choices=('sentinel','panel'))
    p.add_argument("--mc1-decode-sentinel",action='store_true')
    p.add_argument("--mc1-decode-panel",metavar='SENTINEL_SHA256')
    p.add_argument("--deployment-sentinel-ledger",metavar='SHA256')
    p.add_argument("--mc1-quarter-clock",metavar='QUALIFICATION_SHA256')
    p.add_argument("--mc1-quarter-probe",action='store_true',help='observation-only replay of Shakespeare row 64')
    p.add_argument("--mc1-selector",choices=('fixed-reload','fixed-retain','dynamic-retain'))
    p.add_argument("--mc1-selector-clock",metavar='QUALIFICATION_SHA256')
    p.add_argument("--quality-panels",nargs=2,type=Path,metavar=("WIKI_IDS","PLAY_IDS"))
    p.add_argument("--two-ready",choices=('qualify','clock'))
    p.add_argument("--delay-second",action='store_true')
    p.add_argument("--mixed-position",action='store_true')
    p.add_argument("--systems-history",metavar='SHA256',help="two-ready only: sealed ordered disjoint-pair report")
    p.add_argument("--systems-replication",action="store_true",help="use the fixed second single-request systems pair")
    p.add_argument("--free-rank-witness",action="store_true",help="two isolated Shakespeare runs, positions 28/29 only")
    p.add_argument("--pair-gate",nargs=2,metavar=('RESULT','SHA256'))
    p.add_argument("--oracle-prefix-only",action="store_true")
    p.add_argument("--selector-witness",action="store_true")
    p.add_argument("--page-clamp",action="store_true",help="oracle-aided control, not autonomous inference")
    p.add_argument("--sentinel-rows",action="store_true",help="eight autonomous teacher64 physical histories with dense controls")
    p.add_argument("--causal-block64",action="store_true",help="one causal physical scoring block, known history only")
    p.add_argument("--layer-replay",action="store_true",help="original online shapes with one layer of compressed residence")
    p.add_argument("--physical-fixed-bands",choices=('reload','retain'))
    p.add_argument("--quality-first-slice",type=Path,metavar='EIGHT_RESULT',
                   help="only the registered 16 quality scopes, prior pinned eight-history result required")
    p.add_argument("--qualified-layer-replay",nargs=2,metavar=('RESULT','SHA256'),
                   help="six-scope exact qualification, only with --layer-replay --sentinel-rows")
    for k in ("parent","study","swap","lang","packs","shared","crc","kernel"):p.add_argument(k,type=Path)
    p.add_argument("--client-library",type=Path);p.add_argument("--client-sha256")
    p.add_argument("--cold-fixture",type=Path);p.add_argument("--cold-seal")
    p.add_argument("--native-profile",nargs=2,metavar=('JSON','SHA256'))
    launch(p.parse_args())
