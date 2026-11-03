"""Independently validate all C2 rows and apply the predeclared local diagnostic gate."""
import argparse
import json
from pathlib import Path
import subprocess

from prepare_representation import write_json
from harpq.integrity import verify_sha256_file
from harpq.representation_artifacts import read_prepared, read_probe
from harpq.representation_summary import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','probe','results','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('prepared-sha256','probe-sha256','results-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--verify-payloads',action='store_true')
    args = parser.parse_args()
    catalog,protocol = read_prepared(args.prepared,args.prepared_sha256,verify_payloads=args.verify_payloads)
    probe = read_probe(args.probe,args.probe_sha256,args.prepared_sha256,catalog['protocol_sha256'],
                       protocol,verify_payloads=args.verify_payloads)
    result_file = args.results/'results.json'
    verify_sha256_file(result_file,args.results_sha256)
    results = json.loads(result_file.read_text())
    summary = summarize(catalog,probe,results,prepared_hash=args.prepared_sha256,probe_hash=args.probe_sha256)
    summary.update(results_sha256=args.results_sha256,
        verification='payloads' if args.verify_payloads else 'metadata_only',
        source_commit=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[1]),
                                              'rev-parse','HEAD'],text=True).strip())
    verify_sha256_file(result_file,args.results_sha256)
    write_json(args.output,summary)
    print(json.dumps(dict(decision=summary['decision'],row_counts=summary['row_counts'],
        candidates={c:v['pass'] for c,v in summary['conditions'].items() if c!='A05'})),flush=True)


if __name__ == '__main__':
    main()
