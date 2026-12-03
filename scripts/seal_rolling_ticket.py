"""Print a reproducible sha256sum ledger, relative to the first (rejected) study."""
from hashlib import sha256
from pathlib import Path
import sys


def ledger(initial, diagnostic, lease, accepted):
    paths=[]
    def add(folder,names):paths.extend(folder/n for n in names.split())
    add(initial,'execution.sha256 terminal_ticket.py run_rolling_ticket.py launch_rolling_ticket.sh')
    add(initial/'w.serial','scope.json scores.f32')
    add(diagnostic,'diagnose_wave_admission.py diagnose_wave_scope.sh scope.json scores.f32 failed-step.json')
    add(lease,'execution.sha256 terminal_ticket.py run_rolling_ticket.py probe_wave_memory.py probe_wave_memory.sh')
    add(lease/'w.serial','scope.json scores.f32 rejected-step.json')
    for m in ('default','bounded'):
        add(lease/('probe.'+m),'scope.json worker.json scores.f32 memory-probe.json')
    add(lease/'probe.default','addresses.jsonl tickets.jsonl gpu.tsv')
    add(accepted,'execution.sha256 wave_device.py audit_rolling_ticket.py fault_rolling_ticket.py run_rolling_ticket.py')
    add(accepted,'audit_wave_admission.py admissions.json faults.json witness.json report.json')
    add(accepted,'analyze_rolling_phases.py wave_phases.py phases.json external_group_lookahead.py')
    for m in ('early','serial'):
        add(accepted/('w.'+m),'tickets.jsonl gpu.tsv temporal.jsonl addresses.jsonl scope.json worker.json')
    if (accepted/'external/report.json').is_file():add(accepted/'external','report.json')
    if len(set(paths))!=len(paths):raise ValueError('duplicate evidence')
    for p in paths:
        rel=p.relative_to(initial);h=sha256()
        with p.open('rb') as f:
            while block:=f.read(1<<20):h.update(block)
        print(h.hexdigest(),rel,sep='  ')


if __name__=='__main__':ledger(*(Path(a).resolve(strict=True) for a in sys.argv[1:]))
