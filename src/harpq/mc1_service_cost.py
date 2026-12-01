"""Independently decompose the observed cost of serving a second request."""


def service_metrics(ready,release,rx):
    if (len(rx)!=2 or any(len(v)!=4 for v in rx) or not ready<rx[0][0]<=rx[0][1]<=release<rx[1][0]
            or any(a>b for seq in rx for a,b in zip(seq,seq[1:]))):
        raise ValueError('invalid four-token delayed experiment')
    first=[rx[0][0]-ready,rx[1][0]-release]
    components=[[f]+[v[i]-v[i-1] for i in (1,2,3)] for v,f in zip(rx,first,strict=True)]
    return dict(ms_to_both=(max(max(v) for v in rx)-ready)/1e6,first_components_ns=components[0],
                ttft_ns=first,completion_ns=list(map(sum,components)),gaps_ns=[v[1:] for v in components])
