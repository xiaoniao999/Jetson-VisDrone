#!/usr/bin/env bash
# Build only the archived CUDA/TensorRT plugin libraries; never run inference.
set -euo pipefail
plugin_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 - "$plugin_root" "$@" <<'PY'
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

root = Path(sys.argv[1])
parser = argparse.ArgumentParser(description="Compile source-verified plugin libraries; no model build or inference.")
parser.add_argument('--variant', choices=('selected', 'm14', 'attention'), required=True)
parser.add_argument('--cuda-arch', required=True, help='Explicit target, e.g. sm_87 for the original Jetson')
parser.add_argument('--trt-include', type=Path, required=True)
parser.add_argument('--trt-lib', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True, help='New output directory; existing directories are refused')
parser.add_argument('--nvcc', default='nvcc', help='CUDA compiler path or executable name')
parser.add_argument('--dry-run', action='store_true', help='Verify sources and print commands without invoking the compiler')
args = parser.parse_args(sys.argv[2:])
if not re.fullmatch(r'sm_[0-9]+[af]?', args.cuda_arch):
    parser.error('--cuda-arch must be an explicit sm_ architecture')

manifest = json.loads((root / 'manifest.json').read_text())
for source in manifest['source_files']:
    path = root / source['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
        parser.error(f"Source hash mismatch: {source['path']}")
variant = next(item for item in manifest['model_variants'] if item['id'] == args.variant)
libraries = {item['name']: item for item in manifest['libraries']}
output = args.output.resolve()
trt_include, trt_lib = args.trt_include.resolve(), args.trt_lib.resolve()
nvcc = shutil.which(args.nvcc)
if not args.dry_run:
    if nvcc is None:
        parser.error(f'CUDA compiler not found: {args.nvcc}')
    if not (trt_include / 'NvInfer.h').is_file():
        parser.error(f'NvInfer.h not found in {trt_include}')
    if any(not (trt_lib / name).is_file() for name in ('libnvinfer.so', 'libnvinfer_plugin.so')):
        parser.error(f'TensorRT development libraries not found in {trt_lib}')
    if output.exists():
        parser.error(f'Output already exists: {output}; choose a fresh directory')
nvcc = nvcc or args.nvcc
common = [nvcc, '-std=c++17', f'-arch={args.cuda_arch}', '-Xcompiler=-fPIC', f'-I{trt_include}']
link = [f'-L{trt_lib}', '-lnvinfer', '-lnvinfer_plugin']
commands = []
for name in variant['runtime_plugin_load_order']:
    library = libraries[name]
    recipe = library['build_recipe']
    if recipe['mode'] == 'm4_two_stage':
        obj = output / 'residual96.o'
        commands.append(common + recipe['device_flags'] + ['-c', str(root / 'm4_linear96/residual96.cu'), '-o', str(obj)])
        commands.append(common + recipe['wrapper_flags'] + ['-shared', str(root / 'm4_linear96/plugin_v3.cpp'), str(obj)] + link + ['-o', str(output / name)])
    else:
        sources = [str(root / path) for path in library['sources'] if Path(path).suffix in ('.cu', '.cpp')]
        commands.append(common + recipe['flags'] + ['-shared'] + sources + link + ['-o', str(output / name)])

print(f"Verified {len(manifest['source_files'])} sources; variant {args.variant}: {variant['library_count']} libraries.", flush=True)
if args.dry_run:
    for command in commands:
        print(shlex.join(command))
    print('Dry run only: no compiler, model builder or inference was executed.')
    sys.exit(0)

output.mkdir(parents=True, exist_ok=False)
(output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
for command in commands:
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)
order = [str(output / name) for name in variant['runtime_plugin_load_order']]
(output / 'LD_PRELOAD.txt').write_text(os.pathsep.join(order) + '\n')
(output / 'build-result.json').write_text(json.dumps({
    'variant': args.variant,
    'cuda_arch': args.cuda_arch,
    'compiler': nvcc,
    'libraries_sha256': {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in variant['runtime_plugin_load_order']},
    'original_engine_sha256': variant['engine_sha256'],
    'new_binaries_numerically_validated': False,
    'new_binaries_performance_validated': False,
    'inference_or_model_build_started': False,
}, indent=2) + '\n')
print(f'Built libraries in {output}; numerical and performance qualification remain separate steps.')
PY
