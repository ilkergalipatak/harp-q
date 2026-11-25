"""Compare observed CLI events, independent summaries and packet traffic in a shared session per arm."""
import json
from pathlib import Path
import sys


def load(p):
    out={};tokens=[]
    for line in p.read_text().splitlines():
        e=json.loads(line)
        if e['request']!=len(out):raise ValueError('request order')
        if e['event']=='token':
            if e['position']!=len(tokens)+1:raise ValueError('token order')
            tokens.append(e['id'])
        elif e['event']=='done':
            result=e['result']
            if (result['token_ids']!=tokens or not 1<=len(tokens)<=8 or 2 in tokens[:-1] or
                    (len(tokens)<8 and tokens[-1]!=2) or result['model']!='mistral-repaired' or
                    result['prefix']!=2 or result['opening']!='demand' or result['cache_mib']!=[256,256]):
                raise ValueError('wrong CLI stream')
            out[e['request']]=result;tokens=[]
        else:raise ValueError('unknown event')
    if tokens or len(out)!=2:raise ValueError('incomplete CLI stream')
    return out


def compare(serial,verified):
    results=[]
    for i in (0,1):
        a,b=serial[i],verified[i]
        if ({k:v for k,v in a.items() if k!='traffic'}!=
                {k:v for k,v in b.items() if k not in ('traffic','history_verify')}):
            raise ValueError('different generation result')
        if a['traffic']['prompt']!=b['traffic']['prompt']:raise ValueError('prefill changed')
        n=len(a['token_ids'])-1;stat=b['history_verify'];nf=stat['decode_passes']
        eos_credit=stat.get('accepted_eos',False)
        if ((eos_credit and b['token_ids'][-1]!=2) or nf+stat['accepted']-int(eos_credit)!=n or
                not 0<=stat['accepted']<=stat['proposed']):
            raise ValueError('unexplained pass difference')
        if set(a['traffic']['decode'])!=set(b['traffic']['decode']):raise ValueError('missing packet counters')
        for key,count in a['traffic']['decode'].items():
            if count*nf!=b['traffic']['decode'][key]*n:raise ValueError('unexplained weight traffic')
        results.append(dict(tokens=b['token_ids'],text=b['continuation'],**stat))
    return results


if __name__=='__main__':print(json.dumps(compare(*(load(Path(p)) for p in sys.argv[1:])),ensure_ascii=False))
