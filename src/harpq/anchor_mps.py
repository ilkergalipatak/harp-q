"""Admission evidence, not an allocator: refuse unsupported kernels or an unidentified MPS client."""
from decimal import Decimal
import re


def native_only(system,kernel):
    if system!='Linux' or not kernel or re.search('microsoft|wsl',kernel,re.I):
        raise ValueError('native Linux required; WSL results cannot witness the production cap')


def client_limit(servers,clients,limit,pid):
    s=servers.split();c=clients.split()
    m=re.fullmatch(r'(\d+(?:\.\d+)?)\s*([MG])(?:i?B)?',limit.strip(),re.I)
    if (len(s)!=1 or not s[0].isdecimal() or int(s[0])<=0 or not c or not all(v.isdecimal() for v in c)
            or str(pid) not in c or m is None or
            Decimal(m[1])*(1024 if m[2].upper()=='G' else 1)!=2560):
        raise ValueError('private MPS server, client PID or 2560 MiB limit not proven')
    return int(s[0])
