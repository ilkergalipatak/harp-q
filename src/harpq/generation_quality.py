"""Descriptive original-checkpoint comparisons along the emitted quantized history, not corpus PPL."""
import numpy as np


def conditional_choices(quantized,original,tokens):
    if (original.ndim!=2 or quantized.shape!=original.shape or original.shape[0]!=len(tokens) or not tokens
            or any(a.dtype!=np.float32 or not np.isfinite(a).all() for a in (quantized,original))
            or any(type(t) is not int or not 0<=t<original.shape[1] for t in tokens)
            or quantized.argmax(-1).tolist()!=tokens):
        raise ValueError('scores do not describe the emitted quantized history')
    def log_probs(a):
        a=a.astype(np.float64);a-=a.max(axis=1,keepdims=True)
        return a-np.log(np.exp(a).sum(axis=1,keepdims=True))
    lp,lq=log_probs(original),log_probs(quantized)
    ids=np.array(tokens);ii=np.arange(len(ids));selected=original[ii,ids,None]
    # Break exact score ties by lower token ID, the same rule as argmax.
    ranks=1+(original>selected).sum(1)+((original==selected)&(np.arange(original.shape[1])<ids[:,None])).sum(1)
    choices=original.argmax(1).tolist()
    return dict(original_choices=choices,original_ranks=ranks.tolist(),matches=sum(x==y for x,y in zip(tokens,choices)),
                first_different_token=next((i for i,(x,y) in enumerate(zip(tokens,choices),1) if x!=y),None),
                mean_kl_original_to_quantized_nats=float((np.exp(lp)*(lp-lq)).sum(axis=1).mean()),
                mean_original_nll_of_emitted_tokens=float(-lp[ii,ids].mean()))
