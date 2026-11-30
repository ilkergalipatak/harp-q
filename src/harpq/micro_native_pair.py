"""Host-specific preregistration for the four actual Mistral cap-admission clients."""
from hashlib import sha256
import json
import re
from uuid import UUID
from .anchor_mps import native_only, server_limit
from .micro_client import client_cap
from .mixtral_wsl import full_gpu

SERVER_FIELDS=('gpu','boot','server','start','pipe','pipe_inode','limit')


def profile(system,kernel,pre,when,witness,q4_exe,harp_seal,q4_seal):
    native_only(system,kernel)
    full_gpu(pre['gpu']);server_limit(str(pre['server']),pre['limit'])
    if (pre['clients'].split() or str(UUID(pre['boot']))!=pre['boot'] or
            any(type(pre[k]) is not int or pre[k]<=0 for k in ('server','start','pipe_inode'))
            or not pre['pipe'].startswith('/') or pre['pipe']=='/tmp/nvidia-mps'
            or type(when) is not int or when<=0
            or not all(re.fullmatch('[0-9a-f]{64}',v) for v in (witness,q4_exe,harp_seal,q4_seal))):
        raise ValueError('incomplete or occupied native admission environment')
    return dict(version=1,kernel=kernel,server={k:pre[k] for k in SERVER_FIELDS},registered_ns=when,
                witness=witness,q4_exe=q4_exe,harp_seal=harp_seal,q4_seal=q4_seal)


def bind_client(p,r,arm):
    if (arm not in ('harp','q4') or p['version']!=1 or r['mode']!='cap' or
            client_cap(r)!=2560 or r['kernel']!=p['kernel'] or r['gpu']!=p['server']['gpu']
            or not p['registered_ns']<r['launch'] or r['cold']['seal']!=p[arm+'_seal']
            or r['mapped_witness']!=p['witness']
            or any(s[k]!=p['server'][k] for s in (r['pre'],r['post']) for k in SERVER_FIELDS)):
        raise ValueError('model did not witness the preregistered cold native cap')
    lib=r['client_library_sha256'] if arm=='harp' else r['client_lib']
    if lib!=p['witness'] or arm=='q4' and r['executable']!=p['q4_exe']:
        raise ValueError('unregistered native client artifact')
    return 2560


def check_server(p,pre,kernel):
    if pre['clients'].split() or p['kernel']!=kernel or any(pre[k]!=p['server'][k] for k in SERVER_FIELDS):
        raise ValueError('not the preregistered exclusive native server')


def load_profile(path,pin):
    with path.open('rb') as f:data=f.read(16385)
    if len(data)>16384 or sha256(data).hexdigest()!=pin:raise ValueError('wrong native preregistration')
    p=json.loads(data)
    if type(p['version']) is not int or p!=profile('Linux',p['kernel'],dict(p['server'],clients=''),p['registered_ns'],
                  p['witness'],p['q4_exe'],p['harp_seal'],p['q4_seal']):
        raise ValueError('invalid native profile')
    return p
