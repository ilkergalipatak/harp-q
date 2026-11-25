"""Exact artifact and workload identities of the opt-in Mistral memory comparison."""
FAMILY='6d579de4e98700c512eba2a7fd5fa1a0b95eeb5722d12a44f9c9b38cdcd7bf2f'
PACKAGE='d29f0e0c51b7e756e827afaef25bfb90ae06f224a7998126a061bd41cb48e6a7'
UPPER_IDS='72a1cb921507ccf29d042b6bb4bbbcfd10dda1c8f54a828da6038a0da7d76bdc'
CONTROL='5ada97b12890be3767e3ee784988a4e6076642125e0242dd18456c344a71fd58'
# Independently sealed from the pinned package's manifest and all four full aligned packs.
DEMAND_TABLE='5c63d1b7c1c1dbee3e688554f335c5078934fa6dc32b03f53fe4a9f256866430'


def auth32_cases():
    forward=('fast','serial','helper')
    return ((row,lane,rep) for row in (7,31) for rep,lanes in (('A',forward),('B',forward[::-1])) for lane in lanes)


def auth32_name(row,lane,rep):
    if (row,lane,rep) not in auth32_cases():raise ValueError('not a preregistered sustained run')
    return f'response32-r{row}-{lane}-{rep}'


def hybrid_layers(arm):
    if arm not in ('q4_k_m','q6_k'):raise ValueError('expected one of the two GGUF controls')
    return 14 if arm=='q4_k_m' else 10


def case(host,arm):
    if host not in (2,4) or arm not in ('harp','q4','q6'):
        raise ValueError('unknown memory envelope or engine')
    return host,1280 if (host,arm)==(4,'harp') else 256,arm=='harp'


def receipt(original,family,parts):
    if parts.keys()!=original['parts'].keys():raise ValueError('different projection inventory')
    return dict(original,parts={k:v['manifest'] for k,v in parts.items()},manifest_sha256=family['manifest'],
                parent_receipt=family['original'],family_sha256=FAMILY)


def spans(host,length):
    if host not in (2,4) or not 8<=length<=64:raise ValueError('wrong history geometry')
    return [(0,length,2)] if host==2 or length==8 else [(0,8,2),(8,length,3)]
