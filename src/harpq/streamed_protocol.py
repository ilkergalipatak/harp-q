"""Fixed acceptance contract; independent of the model, torch and observations."""
import numpy as np

PROMPTS=((1,15043,3186),(1,450,14744,338))
CASES=tuple((i,p,b) for i in range(2) for p in ('2','4') for b in ('zero','bounded'))+((0,'mixed','bounded'),)
BUDGETS={'zero':(0,0),'bounded':(8<<20,32<<20)}


def schedule(prompt, policy):
    if policy=='mixed': return [2]*len(prompt)+[4]*3
    if policy not in ('2','4'): raise ValueError('unknown policy')
    return [int(policy)]*(len(prompt)+3)


def compare(reference, stream, expected, actual, prompt):
    errors=[]
    margins=[]
    for a,tokens in ((reference,expected),(stream,actual)):
        if (a.shape!=(len(prompt)+3,32000) or a.dtype!=np.float32 or not np.isfinite(a).all()
                or len(tokens)!=4 or list(np.argmax(a[len(prompt)-1:],axis=1))!=tokens):
            raise ValueError('invalid logits or not four self-generated greedy tokens')
        top=np.partition(a,-2,axis=1)[:,-2:]
        margins.append(float(np.min(top[:,1]-top[:,0])))
    errors=np.abs(reference-stream).max(axis=1)
    if expected!=actual or not np.allclose(stream,reference,rtol=2e-3,atol=2e-3):
        raise ValueError(f'parity failed: {expected=} {actual=} max_abs={max(errors)}')
    return dict(max_abs=float(max(errors)),per_step=errors.tolist(),min_top2_margin=margins)
