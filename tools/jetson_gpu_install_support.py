#!/usr/bin/env python3
"""Bounded mirror probes and provenance checks for the GPU environment installer."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import Request, urlopen

PROBE_FILENAME = 'nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_aarch64.whl'
PROBE_SHA256 = 'a6812a554a1ff0413e9c52b84c26c050380649ab9615f9c16bded368ce9f421f'
PROBE_BYTES = 2 * 1024 * 1024
INDEXES = {
    'pypi': 'https://pypi.org/simple',
    'tuna': 'https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple',
    'aliyun': 'https://mirrors.aliyun.com/pypi/simple',
    'huawei': 'https://repo.huaweicloud.com/repository/pypi/simple',
}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.hrefs.append(dict(attrs).get('href', ''))


def probe(name, index):
    result = dict(name=name, index=index, passed=False)
    try:
        page = index.rstrip('/') + '/nvidia-cudnn-cu13/'
        with urlopen(Request(page, headers={'User-Agent': 'pip/24.0'}), timeout=10) as response:
            html = response.read(2 * 1024 * 1024).decode('utf-8')
        parser = Links()
        parser.feed(html)
        links = [urljoin(page, href) for href in parser.hrefs
                 if unquote(urlsplit(href).path).endswith('/' + PROBE_FILENAME)]
        if len(links) != 1 or urlsplit(links[0]).fragment != 'sha256=' + PROBE_SHA256:
            raise RuntimeError('Same-version link with the official SHA256 was not found')
        started = time.monotonic()
        chunks = []
        count = 0
        request = Request(links[0], headers={
            'Range': f'bytes=0-{PROBE_BYTES-1}', 'User-Agent': 'pip/24.0'})
        with urlopen(request, timeout=8) as response:
            if response.status not in (200, 206):
                raise RuntimeError(f'Unexpected HTTP status: {response.status}')
            # Even if Range is ignored, read only a bounded sample and close.
            while count < PROBE_BYTES and time.monotonic() - started < 12:
                chunk = response.read(min(65536, PROBE_BYTES-count))
                if not chunk:
                    break
                chunks.append(chunk)
                count += len(chunk)
        elapsed = time.monotonic() - started
        sample = b''.join(chunks)
        if count < 65536 or not sample.startswith(b'PK\x03\x04'):
            raise RuntimeError('No usable wheel sample was received')
        result.update(passed=True, url=links[0], index_sha256=PROBE_SHA256,
                      sample_bytes=count, sample_sha256=hashlib.sha256(sample).hexdigest(),
                      seconds=elapsed, bytes_per_second=count/max(elapsed, .000001))
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    return result


def fastest(results):
    good = [r for r in results if r.get('passed')]
    if not good:
        raise RuntimeError('All download routes failed; keep the logs and do not reinstall')
    return max(good, key=lambda r: r['bytes_per_second'])


def select_mirror(output):
    if output.exists():
        raise RuntimeError('Mirror output already exists; preserve previous evidence')
    results = []
    with ThreadPoolExecutor(max_workers=len(INDEXES)) as executor:
        pending = [executor.submit(probe, name, index) for name, index in INDEXES.items()]
        for future in as_completed(pending):
            result = future.result()
            results.append(result)
            if result['passed']:
                print(f'MIRROR {result["name"]}: {result["bytes_per_second"]/1e6:.2f} MB/s '
                      f'({result["sample_bytes"]} sample bytes)', flush=True)
            else:
                print(f'MIRROR {result["name"]}: unavailable ({result["error"]})', flush=True)
    report = dict(passed=False, samples=results,
                  scope='Small sample on this machine; sustained download speed may differ. '
                        'Index SHA256 matches official metadata; complete files are verified by pip.')
    try:
        selected = fastest(results)
        report.update(passed=True, selected_index=selected['index'], selected_name=selected['name'])
    finally:
        output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'SELECTED: {selected["index"]}', flush=True)


def validate_resume(project, venv, previous):
    project, venv, previous = project.resolve(), venv.resolve(), previous.resolve()
    if previous.parent != project / 'outputs' or not previous.name.startswith('jetson_gpu_python_'):
        raise RuntimeError('Resume evidence must be a prior GPU installer output under this project')
    if (previous / 'ENVIRONMENT_READY.txt').exists():
        raise RuntimeError('This installation already completed; run the benchmark --check instead')
    for name in ('setup_jetson_gpu_python.sh', 'constraints.txt', 'gpu_wheels.txt'):
        if not (previous / name).is_file():
            raise RuntimeError(f'Missing prior installation evidence: {name}')
    before = json.loads((previous / 'jetson_gpu_python.json').read_text())
    current = json.loads((project / 'tools/jetson_gpu_python.json').read_text())
    for key in ('target', 'packages', 'wheels'):
        if before[key] != current[key]:
            raise RuntimeError(f'Cannot resume a changed installation contract: {key}')
    cfg = (venv / 'pyvenv.cfg').read_text()
    if 'include-system-site-packages = false' not in cfg.lower():
        raise RuntimeError('Resume requires an isolated venv')
    result = subprocess.run([str(venv / 'bin/python'), '-I', '-c',
        'import json,sys; print(json.dumps(dict(prefix=sys.prefix, version=list(sys.version_info[:2]))))'],
        check=True, text=True, capture_output=True, timeout=10)
    actual = json.loads(result.stdout)
    if Path(actual['prefix']).resolve() != venv or actual['version'] != [3, 12]:
        raise RuntimeError('Existing interpreter does not match the expected Python 3.12 venv')
    for entry in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = entry.read_bytes().decode(errors='replace').split('\0')
        except OSError:
            continue
        if args and args[0].startswith(str(venv) + '/') and 'pip' in args and 'install' in args:
            raise RuntimeError('The old pip install is still running; stop it in the original terminal first')
    return dict(venv=str(venv), previous_output=str(previous), contract_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    select = sub.add_parser('select-mirror')
    select.add_argument('--output', type=Path, required=True)
    resume = sub.add_parser('check-resume')
    resume.add_argument('--project', type=Path, required=True)
    resume.add_argument('--venv', type=Path, required=True)
    resume.add_argument('--previous', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == 'select-mirror':
            select_mirror(args.output)
        else:
            print(json.dumps(validate_resume(args.project, args.venv, args.previous), indent=2))
    except Exception as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
