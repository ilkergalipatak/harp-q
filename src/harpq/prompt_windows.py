"""Bound the causal input rows; never silently truncate a prompt or its requested continuation."""


def prompt_windows(length, width, new_tokens, context_limit):
    if (any(type(n) is not int or n<1 for n in (length,width,new_tokens,context_limit))
            or width>8 or length+new_tokens-1>context_limit):
        raise ValueError('invalid row limit or prompt plus decode exceeds context budget')
    return tuple((i,min(i+width,length)) for i in range(0,length,width))
