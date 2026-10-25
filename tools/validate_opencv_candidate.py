#!/usr/bin/env python3
"""Stage an OpenCV candidate, or explicitly activate a previously accepted wheel."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import zipfile

from trt_quality import new_output, read_json, require
from visdrone_contract import sha256, write_json

TOOLS = Path(__file__).resolve().parent
CONTRACT = TOOLS/'opencv_resize_candidate.json'


def wheel_check(path, contract):
    require(path.name == contract['filename'], 'Candidate wheel filename differs')
    require(path.stat().st_size == contract['bytes'] and sha256(path) == contract['sha256'],
            'Candidate wheel size/SHA256 differs from official PyPI metadata')


def unpack(path, target):
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            relative = PurePosixPath(member)
            require(not relative.is_absolute() and '..' not in relative.parts and '\\' not in member,
                    'Unsafe candidate archive path')
        archive.extractall(target)


def letterbox_check(bundle, output):
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox
    from compare_image_detection import read_floats
    output = new_output(output)
    contract = read_json(CONTRACT)
    manifest = read_json(bundle/'manifest.json')
    report = dict(passed=False, opencv=cv2.__version__, cv2_path=cv2.__file__, cases=[],
                  reference_manifest_sha256=sha256(bundle/'manifest.json'))
    (output/'opencv_build.txt').write_text(cv2.getBuildInformation())
    require(cv2.__version__ == contract['cv2_version'], 'Unexpected staged OpenCV version')
    for item in manifest['cases']:
        name = item['name']
        for extension,key in [('png','image_sha256'),('input.bin','input_sha256')]:
            require(sha256(bundle/f'{name}.{extension}') == item[key], 'Frozen input hash changed')
        image = cv2.imread(str(bundle/f'{name}.png'), cv2.IMREAD_COLOR)
        require(image is not None, f'Cannot decode {name}')
        padded = LetterBox(new_shape=(640,640), auto=False, center=True)(image=image)
        tensor = np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)[None], dtype=np.float32)
        tensor /= np.float32(255)
        expected = np.asarray(read_floats(bundle/f'{name}.input.bin')).reshape(1,3,640,640)
        different = int(np.count_nonzero(np.rint(tensor*255) != np.rint(expected*255)))
        maximum = float(np.max(np.abs(tensor-expected)))
        passed = bool(np.isfinite(tensor).all() and different == 0 and maximum <= 1e-7)
        report['cases'].append(dict(name=name, passed=passed, different_uint8_values=different,
                                    input_max_abs_error=maximum))
        print(f'{name}: different_uint8_values={different}, max_abs_error={maximum:.9g}', flush=True)
    report['passed'] = all(item['passed'] for item in report['cases'])
    write_json(output/'comparison.json', report)
    require(report['passed'], 'Candidate resize does not reproduce the frozen input; keep the installed environment')
    print('PASS: candidate OpenCV reproduces all four frozen uint8 inputs', flush=True)


def installed_environment():
    result = subprocess.run([sys.executable,'-I','-c',
        'import cv2,importlib.metadata as m,json; '
        'print(json.dumps(dict(cv2_path=cv2.__file__,opencv=cv2.__version__,packages={n:m.version(n) '
        'for n in ("opencv-python","numpy","torch","torchvision","ultralytics")})))'],
        check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def stage(args):
    contract = read_json(CONTRACT)
    require(platform.machine() == contract['machine'], 'Stage the ARM64 candidate only on the diagnosed Jetson')
    require(sys.version_info[:2] == (3,12) and sys.prefix != sys.base_prefix,
            'Use the existing Jetson Python 3.12 venv')
    wheel_check(args.wheel, contract)
    output = new_output(args.output)
    report = dict(passed=False, environment_modified=None, wheel=contract,
                  scope='Staged OpenCV pixel parity and GPU four-image smoke only; no benchmark')
    try:
        before = installed_environment()
        report['installed_before'] = before
        snapshot = output/'source_snapshot'
        snapshot.mkdir()
        for name in ('opencv_resize_candidate.json','validate_opencv_candidate.py',
                     'benchmark_python.py','compare_image_detection.py'):
            shutil.copy2(TOOLS/name, snapshot/name)
        candidate = output/'candidate_package'
        candidate.mkdir()
        unpack(args.wheel, candidate)
        env = dict(os.environ, PYTHONPATH=str(candidate.resolve()), PYTHONNOUSERSITE='1',
                   YOLO_AUTOINSTALL='false', YOLO_CONFIG_DIR=str((output/'ultralytics_config').resolve()))
        commands = [
            [sys.executable,str(TOOLS/'validate_opencv_candidate.py'),'check',
             '--bundle',str(args.bundle),'--output',str(output/'pixels')],
            [sys.executable,str(TOOLS/'benchmark_python.py'),'smoke',
             '--weights',str(args.weights),'--upstream-source',str(args.upstream_source),
             '--bundle',str(args.bundle),'--output',str(output/'gpu_smoke')],
        ]
        write_json(output/'commands.json', commands)
        for index,(command,log) in enumerate(zip(commands,('pixels.log','gpu_smoke.log')),1):
            print(f'[{index}/2] Running staged candidate: {log}', flush=True)
            with (output/log).open('w') as stream:
                result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            print((output/log).read_text()[-16000:], flush=True)
            require(result.returncode == 0, f'Candidate check failed; evidence: {output/log}')
        after = installed_environment()
        report['installed_after'] = after
        report['environment_modified'] = after != before
        require(after == before, 'Installed package versions/paths changed during the candidate trial')
        smoke = read_json(output/'gpu_smoke/correctness.json')
        pixels = read_json(output/'pixels/comparison.json')
        require(smoke['passed'] and pixels['passed'] and
                smoke['settings']['versions']['opencv'] == contract['cv2_version'], 'Incomplete candidate acceptance')
        require(Path(pixels['cv2_path']).resolve().is_relative_to(candidate.resolve()), 'OpenCV was not loaded from the candidate directory')
        report.update(passed=True, four_image_checks=smoke['checks'])
        (output/'CANDIDATE_VALIDATED.txt').write_text('PASS: staged OpenCV pixels and GPU four-image smoke; installed environment unchanged. No benchmark measured.\n')
        print('PASS: staged OpenCV candidate; installed environment unchanged', flush=True)
    except (OSError,ValueError,RuntimeError,ImportError,KeyError,subprocess.SubprocessError) as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(f'FAIL: {report["error"]}', file=sys.stderr)
    finally:
        if 'installed_before' in report and 'installed_after' not in report:
            try:
                report['installed_after'] = installed_environment()
                report['environment_modified'] = report['installed_after'] != report['installed_before']
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                report['environment_recheck_error'] = str(error)
        write_json(output/'candidate.json', report)
    return 0 if report['passed'] else 1


def activation_requirements(args, before, contract):
    record = read_json(args.candidate/'candidate.json')
    require(record['passed'] and record['environment_modified'] is False
            and (args.candidate/'CANDIDATE_VALIDATED.txt').is_file(), 'Candidate has not passed staged acceptance')
    require(record['installed_after'] == before, 'Installed environment differs from the accepted candidate trial')
    for key in ('filename','version','sha256','bytes'):
        require(record['wheel'][key] == contract[key], f'Accepted candidate wheel differs: {key}')
    pixels = read_json(args.candidate/'pixels/comparison.json')
    smoke = read_json(args.candidate/'gpu_smoke/correctness.json')
    manifest = read_json(args.bundle/'manifest.json')
    names = [item['name'] for item in manifest['cases']]
    require(pixels['passed'] and pixels['reference_manifest_sha256'] == sha256(args.bundle/'manifest.json')
            and [item['name'] for item in pixels['cases']] == names
            and all(item['passed'] and item['different_uint8_values'] == 0 for item in pixels['cases']),
            'Accepted candidate pixel evidence/reference differs')
    require(smoke['passed'] and smoke['settings']['versions']['opencv'] == contract['cv2_version']
            and smoke['settings']['versions']['cuda_available']
            and [item['name'] for item in smoke['checks']] == names, 'Accepted GPU smoke is incomplete')
    require(smoke['settings']['weights_sha256'] == sha256(args.weights)
            and smoke['settings']['upstream_source']['sha256'] == sha256(args.upstream_source),
            'Model or original Python source differs from candidate acceptance')
    for name in ('benchmark_python.py','compare_image_detection.py'):
        require(sha256(TOOLS/name) == sha256(args.candidate/'source_snapshot'/name),
                f'Correctness implementation changed after acceptance: {name}')
    return record


def activation_plan():
    contract = read_json(CONTRACT)
    print(json.dumps(dict(action='activate_only_after_user_confirmation',
        target_package=f'opencv-python=={contract["version"]}', wheel_sha256=contract['sha256'],
        pip_policy=['--no-index','--no-deps'],
        requirements='Previously accepted staged candidate, same installed environment/model/reference/source',
        after_install='pip check; fixed four-image pixels; actual GPU four-image smoke; other package versions unchanged',
        benchmark='Not started by this activation command'),indent=2))


def activate(args):
    contract = read_json(CONTRACT)
    require(platform.machine() == contract['machine'] and sys.version_info[:2] == (3,12)
            and sys.prefix != sys.base_prefix, 'Activate only inside the existing Jetson Python 3.12 venv')
    wheel_check(args.wheel, contract)
    before = installed_environment()
    acceptance = activation_requirements(args, before, contract)
    output = new_output(args.output)
    report = dict(passed=False, installed_before=before, wheel=contract,
                  candidate_evidence=str(args.candidate.resolve()), candidate_json_sha256=sha256(args.candidate/'candidate.json'))
    env = dict(os.environ, PYTHONNOUSERSITE='1', PIP_CONFIG_FILE='/dev/null', YOLO_AUTOINSTALL='false',
               YOLO_CONFIG_DIR=str((output/'ultralytics_config').resolve()))
    env.pop('PYTHONPATH',None)
    env.pop('PYTHONHOME',None)
    def execute(command, log, show=True):
        with (output/log).open('w') as stream:
            result = subprocess.run([str(item) for item in command],env=env,stdout=stream,stderr=subprocess.STDOUT)
        if show:
            print((output/log).read_text()[-16000:],flush=True)
        require(result.returncode == 0, f'Activation step failed; preserve {output/log}')
    try:
        write_json(output/'accepted_candidate.json', acceptance)
        execute([sys.executable,'-I','-m','pip','freeze'],'packages_before.txt',show=False)
        command = [sys.executable,'-I','-m','pip','install','--no-input','--disable-pip-version-check',
                   '--no-index','--no-deps',str(args.wheel.resolve()),'--report',str(output/'pip_install_report.json')]
        write_json(output/'install_command.json', command)
        print('[1/3] Install the accepted local OpenCV wheel; dependencies are not resolved',flush=True)
        execute(command,'install.log')
        execute([sys.executable,'-I','-m','pip','check'],'pip_check.log')
        after = installed_environment()
        report['installed_after'] = after
        expected = dict(before['packages'], **{'opencv-python':contract['version']})
        require(after['packages'] == expected and after['opencv'] == contract['cv2_version'],
                'Installed versions differ beyond the intended OpenCV change')
        require(Path(after['cv2_path']).resolve().is_relative_to(Path(sys.prefix).resolve()),
                'Installed OpenCV did not load from the target venv')
        print('[2/3] Recheck installed OpenCV pixels and actual GPU detections',flush=True)
        execute([sys.executable,TOOLS/'validate_opencv_candidate.py','check','--bundle',args.bundle,
                 '--output',output/'pixels'],'pixels.log')
        execute([sys.executable,TOOLS/'benchmark_python.py','smoke','--weights',args.weights,
                 '--upstream-source',args.upstream_source,'--bundle',args.bundle,
                 '--output',output/'gpu_smoke'],'gpu_smoke.log')
        require(read_json(output/'pixels/comparison.json')['passed']
                and read_json(output/'gpu_smoke/correctness.json')['passed'],'Installed OpenCV acceptance failed')
        execute([sys.executable,'-I','-m','pip','freeze'],'packages_after.txt',show=False)
        report['passed'] = True
        (output/'OPENCV_ACTIVATED.txt').write_text('PASS: installed OpenCV 4.11.0.86 pixels and GPU four-image smoke; other tracked package versions unchanged. No benchmark measured.\n')
        print('[3/3] PASS: installed OpenCV pixels and GPU four-image smoke',flush=True)
    except (OSError,ValueError,RuntimeError,ImportError,KeyError,subprocess.SubprocessError) as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(f'FAIL: {report["error"]}',file=sys.stderr)
    finally:
        write_json(output/'activation.json',report)
    return 0 if report['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    sub.add_parser('activation-plan')
    check = sub.add_parser('check')
    check.add_argument('--bundle',type=Path,required=True)
    check.add_argument('--output',type=Path,required=True)
    staged = sub.add_parser('stage')
    for flag in ('bundle','output','wheel','weights','upstream-source'):
        staged.add_argument('--'+flag,type=Path,required=True)
    activated = sub.add_parser('activate')
    activated.add_argument('--apply',action='store_true',help='Explicitly install the already accepted local wheel')
    for flag in ('bundle','output','wheel','weights','upstream-source','candidate'):
        activated.add_argument('--'+flag,type=Path,required=True)
    args = parser.parse_args()
    try:
        if args.action == 'activation-plan' or (args.action == 'activate' and not args.apply):
            activation_plan()
            return 0
        if args.action == 'check':
            letterbox_check(args.bundle, args.output)
            return 0
        return stage(args) if args.action == 'stage' else activate(args)
    except (OSError,ValueError,RuntimeError,ImportError,KeyError,zipfile.BadZipFile) as error:
        print(f'FAIL: {error}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
