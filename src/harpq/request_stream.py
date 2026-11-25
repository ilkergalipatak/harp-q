"""Ordered events for independent prompts sharing only a model/weight-cache session."""


def serve_prompts(prompts, open_model, publish, *, stream):
    if not prompts or any(not isinstance(p,str) or not p.strip() for p in prompts):
        raise ValueError('provide at least one non-empty prompt')
    with open_model() as infer:
        for request,prompt in enumerate(prompts):
            position=0
            def on_token(token):
                nonlocal position
                position+=1
                if stream:
                    publish(dict(event='token',request=request,position=position,id=token))
            result=infer(prompt,on_token)
            publish(dict(event='done',request=request,result=result) if stream else result)
