"""Policies admitted only for the MC1 midpoint physical selector experiment."""
QUALITY='bbcd0a9fc8ad26717327742a1e336673d288b0f559b814d9e4b4b65013a6ac69'
SCREEN='ad1df993bf52bbe53d97dde14b2b1e89fda7e3b78d197fb2c2939ad4e31bdbd0'


def policy(name):
    if name not in ('fixed-reload','fixed-retain','dynamic-retain'):
        raise ValueError('not a registered MC1 physical selector')
    return ('micro' if name=='dynamic-retain' else 'staticmicro', name!='fixed-reload')
