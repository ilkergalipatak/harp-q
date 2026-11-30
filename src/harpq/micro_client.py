"""Link live, prompt-only token events to the current eight-page Mistral worker."""
from hashlib import sha256
from .anchor_mps import check_exchange, client_limit, native_only, server_limit
from .anchor_wire import decode_request, score_events

WIKI_REQUEST_SHA='5747cba64ddf0eb16c121e0c433d1206d1481150e10953b854e0a14d47cea6d1'


def q4_request(text):
    request=text.strip()
    horizon,_,_=decode_request(request,'own')
    if horizon!=4 or sha256(request.encode('ascii')).hexdigest()!=WIKI_REQUEST_SHA:
        raise ValueError('not the same registered prompt as the eight-page worker')
    return request


def client_cap(raw):
    gpu, mode = raw['gpu'], raw['mode']
    cap = check_exchange(mode, raw['hello'], raw['reply'], raw['pid'], raw['peer'], gpu)
    if raw['rc'] != 0 or raw['client_cap_mib'] != cap:
        raise ValueError('failed client or inconsistent cap')
    if mode == 'cap':
        native_only('Linux', raw['kernel'])
        pre, post = raw['pre'], raw['post']
        if (pre['gpu'] != gpu or pre['clients'].split() or post['clients'].split() != [str(raw['pid'])]
                or any(pre[k] != post[k] for k in ('server','start','limit','pipe','pipe_inode','gpu'))):
            raise ValueError('private MPS server or exclusive client drift')
        server_limit(str(pre['server']), pre['limit'])
        client_limit(str(post['server']), post['clients'], post['limit'], raw['pid'])
    return cap


def candidate_receipt(raw, model, gib, library_sha):
    gpu=raw['gpu'];cap=client_cap(raw)
    policy = dict(gpu=gpu, budget='small', placement='row', mode='scan', threads=8,
                  up_band_pages=8, client_witness=library_sha)
    if (gib not in (2,4) or model['host_admission']['gib'] != gib or
            any(model.get(k) != v for k,v in policy.items()) or set(model['panels']) != {'own'}):
        raise ValueError('not the registered candidate')
    horizon, prompt, _ = decode_request(raw['request'], 'own')
    scored = score_events(raw['launch'], raw['events'], raw['request'], 'own')
    own = model['panels']['own']
    prefill, steps = own['prefill'], own['steps']
    if (horizon != 4 or prefill['inputs'] != prompt or len(prefill['predictions']) != len(prompt)
            or scored['tokens'] != [prefill['predictions'][-1], *[s['next'] for s in steps]]
            or scored['last_inputs'] != [prompt[-1], *[s['input'] for s in steps]]):
        raise ValueError('model record and observed stream disagree')
    return dict(gpu=gpu, pid=raw['pid'], host_gib=gib, tokens=scored['tokens'],
                stop=scored['stop'], client_cap_mib=cap, comparison_eligible=False)
