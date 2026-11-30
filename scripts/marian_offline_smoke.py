"""CPU functional witness for the public Marian assets. Not a quantized or timed arm."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys


def run(a):
    # Append rather than prepend: keep the existing model environment's pinned torch/numpy.
    sys.path.append(str(a.local_sentencepiece))
    import torch
    from transformers import MarianMTModel,MarianTokenizer
    from budget_scope import cgroup
    from harpq.marian_assets import FILES,REVISION,verify_asset
    cgroup(4);torch.set_num_threads(2)
    receipt=json.loads(a.receipt.read_bytes())
    if receipt["revision"]!=REVISION or receipt["sha256"]!={n:verify_asset(a.assets/n,*v) for n,v in FILES.items()}:
        raise ValueError("offline package identity")
    tokenizer=MarianTokenizer.from_pretrained(a.assets,local_files_only=True)
    model=MarianMTModel.from_pretrained(a.assets,local_files_only=True,weights_only=True,
                                        torch_dtype=torch.float32).eval()
    cfg=model.config
    if (cfg.encoder_layers,cfg.decoder_layers,cfg.d_model,cfg.encoder_ffn_dim,cfg.decoder_ffn_dim,
        cfg.encoder_attention_heads,cfg.decoder_attention_heads,cfg.activation_function)!=(6,6,512,2048,2048,8,8,"swish"):
        raise ValueError("unexpected classic model")
    rows=[]
    with torch.inference_mode():
        for text in ("The train is late.","The book is on the table."):
            inp=tokenizer(text,return_tensors="pt")
            y=model.generate(**inp,do_sample=False,num_beams=1,max_new_tokens=24)
            # Also execute the ordinary teacher-forced graph over the emitted sequence.
            ref=model(**inp,decoder_input_ids=y[:,:-1],use_cache=False)
            if not torch.isfinite(ref.logits).all() or y[0,-1].item()!=cfg.eos_token_id:raise ValueError("invalid decode")
            raw=y[0,1:].tolist();agree=int((ref.logits.argmax(-1)==y[:,1:]).sum())
            rows.append(dict(source=text,input_ids=inp.input_ids[0].tolist(),generated=raw,
                             translation=tokenizer.decode(raw,skip_special_tokens=True),teacher_argmax_matches=agree))
    result=dict(revision=REVISION,num_parameters=sum(p.numel() for p in model.parameters()),rows=rows,
                device="cpu",scored_quality=False,quantized=False)
    with a.out.open("x") as f:json.dump(result,f,sort_keys=True,ensure_ascii=False)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("assets","receipt","local_sentencepiece","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
