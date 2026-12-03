"""Classify a stopped transport probe, not a rejected model execution."""


def unscored_timeout(scope,log,files):
    return (files=={'scope.json','board.csv'} and scope['status']==1 and
            not any(scope['after']['events'][k] for k in ('high','max','oom','oom_kill')) and
            all(s in log for s in ('idle=check_idle(GPU)','subprocess.TimeoutExpired:',
                                   '/mnt/c/Windows/System32/nvidia-smi.exe','timed out after 10 seconds')))
