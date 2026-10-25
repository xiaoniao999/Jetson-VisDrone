#!/usr/bin/env python3
"""Read-only Jetson/Python diagnosis; works when pip and torch are absent.

May be sent to `ssh HOST 'python3 -'` on stdin. No packages or settings are
changed. Existing GPU PyTorch receives only a tiny arithmetic probe, no model.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

PROBE = r'''
import contextlib, importlib.util, importlib.metadata, json, platform, sys
result = dict(executable=sys.executable, python=platform.python_version(), modules={})
for name in ('torch', 'torchvision', 'ultralytics', 'cv2', 'numpy', 'pip'):
    try:
        spec = importlib.util.find_spec(name)
        result['modules'][name] = spec.origin if spec else None
    except Exception as error:
        result['modules'][name] = None
        result.setdefault('errors', {})[name] = str(error)
result['gpu_probe_passed'] = False
if result['modules']['torch']:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            result.update(torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                          cuda_available=torch.cuda.is_available())
            if torch.cuda.is_available():
                result.update(gpu=torch.cuda.get_device_name(0),
                              capability=list(torch.cuda.get_device_capability(0)),
                              compiled_architectures=torch.cuda.get_arch_list())
                tensor = torch.tensor([1.0, 2.0], device='cuda:0')
                value = float((tensor * tensor).sum().item())
                torch.cuda.synchronize(0)
                result['gpu_probe_passed'] = value == 5.0
    except Exception as error:
        result['torch_error'] = str(error)
try:
    result['ultralytics_version'] = importlib.metadata.version('ultralytics')
except importlib.metadata.PackageNotFoundError:
    result['ultralytics_version'] = None
result['ready_for_benchmark'] = bool(result['gpu_probe_passed']
    and result['ultralytics_version'] == '8.4.163'
    and all(result['modules'][k] for k in ('torchvision', 'cv2', 'numpy')))
print(json.dumps(result))
'''


def candidates(home):
    found = [Path(sys.executable)]
    for name in ('python3', 'python'):
        if shutil.which(name): found.append(Path(shutil.which(name)))
    for variable in ('VIRTUAL_ENV', 'CONDA_PREFIX'):
        if os.environ.get(variable): found.append(Path(os.environ[variable])/'bin/python')
    for root in (Path.cwd(), home/'Jetson-VisDrone', home/'workspace/Jetson-VisDrone', home):
        found += [root/name/'bin/python' for name in ('.venv', 'venv', 'env')]
    patterns = ['*/pyvenv.cfg', '.venvs/*/pyvenv.cfg', 'venvs/*/pyvenv.cfg',
                'envs/*/pyvenv.cfg', '.virtualenvs/*/pyvenv.cfg', '.conda/envs/*/pyvenv.cfg']
    for pattern in patterns:
        found += [p.parent/'bin/python' for p in sorted(home.glob(pattern))]
    for name in ('miniconda3', 'anaconda3', 'miniforge3', 'mambaforge'):
        found.append(home/name/'bin/python')
        found += sorted((home/name/'envs').glob('*/bin/python'))
    found += sorted((home/'.conda/envs').glob('*/bin/python'))
    # Keep invocation paths: resolving a venv symlink would lose its environment.
    return list(dict.fromkeys(str(p.absolute()) for p in found if p.is_file() and os.access(p, os.X_OK)))[:20]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only-current', action='store_true', help='Inspect only the invoking interpreter')
    args=parser.parse_args()
    report=dict(machine=platform.machine(), system_python=sys.executable,
                python=platform.python_version(), environments=[])
    for label, filename in (('os_release','/etc/os-release'), ('l4t','/etc/nv_tegra_release')):
        path=Path(filename)
        report[label]=path.read_text().strip() if path.is_file() else None
    free=shutil.disk_usage(Path.home()).free
    report['home_disk_free_gib']=round(free/1024**3,2)
    query=subprocess.run(['dpkg-query','-W','-f=${Version}','nvidia-jetpack'],
                         capture_output=True,text=True) if shutil.which('dpkg-query') else None
    report['jetpack_package_version']=query.stdout.strip() if query and query.returncode==0 else None
    cuda=Path('/usr/local/cuda/version.json')
    report['cuda_version_file']=json.loads(cuda.read_text()) if cuda.is_file() else None
    interpreters=[sys.executable] if args.only_current else candidates(Path.home())
    for interpreter in interpreters:
        print('Checking Python environment: '+interpreter, file=sys.stderr, flush=True)
        try:
            result=subprocess.run([interpreter,'-c',PROBE],stdin=subprocess.DEVNULL,
                                  capture_output=True,text=True,timeout=30)
            value=json.loads(result.stdout) if result.returncode==0 else dict(error=result.stderr[-3000:])
            value['invoked_as']=interpreter
            if result.stderr.strip():value['diagnostics']=result.stderr[-3000:]
        except (OSError,ValueError,subprocess.TimeoutExpired) as error:
            value=dict(invoked_as=interpreter,error=str(error))
        report['environments'].append(value)
    report['ready_python_paths']=[p['invoked_as'] for p in report['environments'] if p.get('ready_for_benchmark')]
    report['gpu_pytorch_paths']=[p['invoked_as'] for p in report['environments'] if p.get('gpu_probe_passed')]
    report['next_action']='reuse_existing_python' if report['ready_python_paths'] else (
        'add_missing_benchmark_packages_to_existing_gpu_environment' if report['gpu_pytorch_paths'] else
        'choose_a_compatible_gpu_pytorch_environment_after_review')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
