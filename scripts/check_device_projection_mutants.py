"""Exercise two intentionally broken native operators in a NEW disposable checkout only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--new-directory', required=True, type=Path)
    args = p.parse_args()
    root = args.new_directory.resolve()
    root.mkdir(exist_ok=False)
    source = Path(__file__).resolve().parents[1]
    build = root / 'build'
    fixture = root / 'src'
    # Include the exact working sources under test, never .git, weights or builds.
    listing = subprocess.check_output(['git','ls-files','-co','--exclude-standard','-z','--',
        'CMakeLists.txt','native','scripts','src','tests'], cwd=source)
    for name in listing.decode().strip('\0').split('\0'):
        dest = fixture / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
    def command(label, argv):
        with (root/f'{label}.log').open('w') as log:
            return subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=240).returncode
    if command('configure',['cmake','-S',str(fixture),'-B',str(build),'-DBUILD_TESTING=ON',
            '-DHARPQ_ENABLE_CUDA=ON','-DHARPQ_ENABLE_IO_URING=ON','-DCMAKE_CUDA_ARCHITECTURES=89',
            '-DCMAKE_CXX_COMPILER=/usr/bin/g++-12','-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12',
            '-DCMAKE_BUILD_TYPE=Release',f'-DPython3_EXECUTABLE={sys.executable}']):
        raise RuntimeError('disposable CUDA configuration failed')
    target = fixture/'native/src/device_projection.cpp'
    original = target.read_text()
    outcomes = {}
    def check(label, needle=None):
        if command(label+'-build',['cmake','--build',str(build),'--target','harpq_device_projection_probe','-j4']):
            raise RuntimeError(f'{label} build failed; not a detected mutant')
        status = command(label,['ctest','--test-dir',str(build),'-R','^native.device_projection$','-V'])
        log = (root/f'{label}.log').read_text()
        if ('1/1 Test' not in log or 'Skipped' in log or
                (needle is None and (status or 'two nonblocking caller streams' not in log)) or
                (needle is not None and (not status or needle not in log))):
            raise RuntimeError(f'unexpected {label} outcome; inspect {root}/{label}.log')
        outcomes[label] = {'source_sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'exit': status}
    mutations = [
        ('row_readback','    consumer.Wait();',
         '    consumer.Wait();\n    float host_rows[128];\n'
         '    Check(cudaMemcpy(host_rows,scratch_->data,rows*sizeof(float),cudaMemcpyDeviceToHost));',
         "'activation_d2h': "),
        ('missing_wait','    Check(cudaStreamWaitEvent(stream, ready_, 0));',
         '    // disposable mutant: omitted seed wait', 'consumer missing stage seed dependency'),
    ]
    try:
        for label, before, after, reason in mutations:
            if original.count(before) != 1:
                raise RuntimeError('mutation site not unique')
            target.write_text(original.replace(before, after))
            check(label, reason)
    finally:
        target.write_text(original)
    check('restored')
    if target.read_bytes() != (source/'native/src/device_projection.cpp').read_bytes():
        raise RuntimeError('restored source identity drifted')
    print(json.dumps(outcomes, sort_keys=True))


if __name__ == '__main__':
    main()
