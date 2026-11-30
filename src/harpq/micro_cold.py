"""Identity of the exact Mistral data view used by the eight-page worker."""
import json
from .integrity import sha256_file

PAYLOAD='214dbfaaa0e8670710d60fb343d761b9d5b25f445e2fe7cf1e5fabd298c0863e'


def load_sealed(path,pin):
    if path.stat().st_size>1<<20 or sha256_file(path)!=pin:raise ValueError('wrong cold fixture metadata')
    return json.loads(path.read_text())


def candidate_files(fixture):
    data=load_sealed(fixture/'files.json',PAYLOAD)
    del data['external/model.gguf']  # Q4 owns a separate, already sealed private inode
    return data


def visible_files(names,packs,shared,maps,fit,group,rows):
    out={};routing={'maps.npz':maps,'fit.json':fit,'rows.sha':rows}
    for name in names:
        area,leaf=name.split('/')
        if leaf in ('','.','..'):raise ValueError('invalid payload name')
        if area=='grouped':
            out[name]=[group/leaf]
            if leaf.endswith(('.up_proj.0','.up_proj.1')):out[name].append(packs/leaf)
        elif area in ('shared','packs'):out[name]=[(shared if area=='shared' else packs)/leaf]
        elif area=='routing' and leaf in routing:out[name]=[routing[leaf]]
        else:raise ValueError('unknown candidate file: '+name)
    return out


def verify_views(model,views):
    count=0
    for name,paths in views.items():
        for p in paths:
            if not p.samefile(model/name):raise ValueError('worker uses a different inode: '+name)
            count+=1
    return count
