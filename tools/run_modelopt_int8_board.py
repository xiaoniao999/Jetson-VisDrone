#!/usr/bin/env python3
"""Stage a private ModelOpt package, native-build and smoke; always retrieve logs."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

from modelopt_int8_board import verify_package, sha, write

ROOT = Path(__file__).resolve().parents[1]


def execute(command, log):
    with log.open('w') as stream:
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--batch', required=True)
    parser.add_argument('--socket', default='/tmp/jetson-visdrone-modelopt.sock')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', args.batch) or args.batch in ['.', '..']:
        parser.error('Invalid batch')
    package = args.package.resolve()
    verify_package(package)
    target = 'zhang@192.168.50.2'
    board = '/home/zhang/Jetson-VisDrone'
    remote = board+'/outputs/'+args.batch
    ssh = ['ssh', '-F', '/dev/null', '-S', args.socket, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    if args.plan:
        print(json.dumps(dict(remote_output=remote, package=str(package), steps=[
            'Verify immutable accepted source/FP16 identities', 'Stage private caller, Q/DQ model and frozen four-image bundle',
            'Jetson native strongly typed build, TF32 off, 2048MiB workspace cap',
            'Inspector INT8 evidence and four fixed-input raw smoke',
            'Retrieve complete output and logs even if a board step fails'],
            quality_and_performance_acceptance=False), indent=2))
        return 0
    output = ROOT/'outputs'/args.batch
    output.mkdir(exist_ok=False)
    source_gate = json.loads((ROOT/'outputs/fp16_profile_20261022_142237_depsfix/measurement/quality_gate.json').read_text())
    sources = source_gate['source_sha256']
    for name, digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Accepted core changed: '+name)
    write(output/'accepted_sources.json', sources)
    staged = False
    status = 1
    commands = []
    def run(command, name):
        commands.append(command)
        write(output/'transport_commands.json', commands)
        code = execute(command, output/name)
        if code:
            raise RuntimeError(f'{name}: exit {code}; retained in {output}')
    try:
        create = "from pathlib import Path; p=Path("+repr(remote)+"); p.mkdir(parents=True,exist_ok=False); (p/'package').mkdir(); (p/'bundle').mkdir(); (p/'callers').mkdir()"
        run(ssh+[target, shlex.join(['python3', '-c', create])], 'stage_remote.log')
        staged = True
        transport = shlex.join(ssh)
        def sync(paths, destination, log):
            run(['rsync', '-a', '-e', transport, *map(str, paths), target+':'+destination], log)
        sync([package/n for n in ['model.onnx', 'inspection.json', 'configuration.json', 'session_audit.json',
                                 'QDQ_COMPLETE.txt']], remote+'/package/', 'stage_package.log')
        sync([ROOT/'tools/modelopt_int8_board.py'], remote+'/callers/', 'stage_caller.log')
        sync([output/'accepted_sources.json'], remote+'/', 'stage_sources.log')
        sync([ROOT/'outputs/image_inputs'/n for n in ['manifest.json', 'scene.png', 'scene.input.bin',
              'wide_odd.png', 'wide_odd.input.bin', 'tall_odd.png', 'tall_odd.input.bin', 'blank.png', 'blank.input.bin']],
              remote+'/bundle/', 'stage_bundle.log')
        for action, extra in [('build', ['--package', remote+'/package']),
                              ('smoke', ['--engine', remote+'/engine', '--bundle', remote+'/bundle'])]:
            result = remote+('/engine' if action == 'build' else '/smoke')
            command = ['python3', remote+'/callers/modelopt_int8_board.py', action,
                       '--project', board, '--sources', remote+'/accepted_sources.json', '--output', result, *extra]
            # Redirect the complete remote step stream before invoking Python.
            shell = shlex.join(command)+' > '+shlex.quote(remote+'/'+action+'_session.log')+' 2>&1'
            run(ssh+[target, shell], action+'_ssh.log')
        status = 0
    finally:
        if staged:
            (output/'pulled').mkdir(exist_ok=True)
            retrieval = execute(['rsync', '-a', '-e', shlex.join(ssh), target+':'+remote+'/', str(output/'pulled')+'/'],
                                output/'retrieve.log')
            if retrieval:
                status = 1
        else:
            retrieval = None
        write(output/'status.json', dict(native_build_and_smoke_exit=status, retrieval_exit=retrieval,
              remote_path=remote, full_quality_accepted=False, performance_measured=False))
        print('Board evidence retained: '+str(output), flush=True)
    if status:
        return status
    if not (output/'pulled/smoke/SMOKE_INFERENCE_COMPLETE.txt').is_file():
        raise ValueError('Retrieved smoke completion is missing')
    print('NATIVE_BUILD_AND_SMOKE_COLLECTED; full quality and performance pending', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
