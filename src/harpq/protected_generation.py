"""Width-one prompt feeding and independent equivalence checks for a complete request."""
import re


def greedy(prompt, length, step):
    if (not prompt or any(type(v) is not int or not 0 <= v < 32000 for v in prompt)
            or type(length) is not int or length < 1):
        raise ValueError("invalid Mistral prompt or generation limit")
    result = []
    for pos in range(len(prompt)+length-1):
        token = prompt[pos] if pos < len(prompt) else result[-1]
        top = step(pos,token)
        if type(top) is not int or not 0 <= top < 32000:
            raise ValueError("invalid next token")
        if pos >= len(prompt)-1:
            result.append(top)
            if top == 2:  # Mistral EOS
                break
    return result


def compare(left, right, prompt, length):
    """Reconstruct feedback, not just equality: two identical broken runs must fail."""
    def validate(seq):
        seen = 0
        def step(pos, token):
            nonlocal seen
            if pos >= len(seq):
                raise ValueError("truncated request")
            r = seq[pos]
            if r["pos"] != pos or r["input"] != token or r["context"] != pos+1:
                raise ValueError("broken autoregressive trajectory")
            if any(not re.fullmatch("[0-9a-f]{64}",r[k]) for k in
                   ("logits","kv","mask","inputs","products")):
                raise ValueError("missing numerical witness")
            seen += 1
            return r["top"]
        output = greedy(prompt,length,step)
        if seen != len(seq):
            raise ValueError("unexpected context after completion")
        return output
    tokens = validate(left)
    if tokens != validate(right):
        raise ValueError("different generated token IDs")
    for a,b in zip(left,right,strict=True):
        for k in ("pos","input","top","context","logits","kv","mask","inputs","products"):
            if a[k] != b[k]:
                raise ValueError(f"different {k} at position {a['pos']}")
    return tokens
