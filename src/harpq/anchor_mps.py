"""Admission evidence, not an allocator: refuse unsupported kernels or an unidentified MPS client."""
from decimal import Decimal
import re


def native_only(system,kernel):
    if system!='Linux' or not kernel or re.search('microsoft|wsl',kernel,re.I):
        raise ValueError('native Linux required; WSL results cannot witness the production cap')


def client_limit(servers,clients,limit,pid):
    server=server_limit(servers,limit);c=clients.split()
    if str(pid) not in c or not all(v.isdecimal() for v in c):raise ValueError('actual MPS client PID not proven')
    return server


def server_limit(servers,limit):
    s=servers.split()
    m=re.fullmatch(r'(\d+(?:\.\d+)?)\s*([MG])(?:i?B)?',limit.strip(),re.I)
    if (len(s)!=1 or not s[0].isdecimal() or int(s[0])<=0 or m is None or
            Decimal(m[1])*(1024 if m[2].upper()=='G' else 1)!=2560):
        raise ValueError('private MPS server, client PID or 2560 MiB limit not proven')
    return int(s[0])


def check_exchange(mode,hello,reply,pid,peer,gpu):
    if (type(pid)!=int or pid<=0 or peer!=pid or hello!=f'CLIENT {pid} {gpu}' or
            not re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',gpu)):
        raise ValueError('actual worker PID, kernel sender or CUDA UUID mismatch')
    if mode=='identity' and reply=='IDENTITY':return None
    if mode=='cap' and reply=='CODES 0 2 0':return 2560
    raise ValueError('invalid client witness')
