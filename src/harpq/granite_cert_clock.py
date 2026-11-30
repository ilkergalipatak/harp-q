"""Registered request and wave order for the two-mode, one-binary Granite clock."""
PANEL='1e7590c772916eefb9e53e1de551ba29d9053e756e9d4f5eef864c32efcffdec'
PREVIOUS='e693c1e57dd27ad313f7ff8769b5ec06b1997076e5f98d93010f44389eedf34d'


def panel_view(panel,wave,period):
    if wave not in (0,1) or period not in range(4):raise ValueError('unknown wave or period')
    warm=panel['warmups'];scored=panel['prompts']
    if len(warm)!=2 or len(scored)!=16 or any(len(row)!=16 for row in warm+scored):
        raise ValueError('not the 16-prompt clock panel')
    batch=scored[8*wave:8*(wave+1)]
    return warm+(batch[::-1] if period%2 else batch)


def clock_jobs(measure):
    for b in ('tight','wide'):
        for i,arm in enumerate('ABBA' if measure else 'AB'):
            for k in ((1,0) if measure and i%2 else (0,1)):
                yield b,(f'p{i}-{k}' if measure else f'q{arm}-{k}'),arm,k,(i if measure else 0)
