#!/usr/bin/env python3
"""Check the five primary documents, local links, Bash syntax and archive hashes.

Does not execute documented commands or access external URLs.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ('README.md', 'docs/development.md', 'docs/model-analysis.md',
           'docs/performance-optimization.md', 'docs/accuracy-validation.md')


def without_code(text):
    return re.sub(r'^```[^\n]*\n.*?^```\s*$', '', text, flags=re.M | re.S)


def anchors(text):
    counts, result = Counter(), set()
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*#*\s*$', without_code(text), flags=re.M):
        heading = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', heading)
        slug = re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-')
        result.add(slug + (f'-{counts[slug]}' if counts[slug] else ''))
        counts[slug] += 1
    return result


def check(root):
    errors, link_count, blocks, commands = [], 0, 0, 0
    active = {'README.md', *[str(p.relative_to(root)) for p in (root / 'docs').glob('*.md')]}
    if active != set(PRIMARY) or list((root / 'docs/results').glob('*.md')):
        errors.append(f'Expected only five primary Markdown documents, found {sorted(active)}')
    paths = [root / name for name in PRIMARY] + [root / 'THIRD_PARTY.md']
    # User-requested companion studies keep the five primary entry points intact.
    paths += sorted((root / 'docs/reports').glob('*.md'))
    paths += sorted((root / 'docs/archive').rglob('*.md'))
    for path in paths:
        if not path.is_file():
            errors.append(f'Missing document: {path.relative_to(root)}')
            continue
        content = path.read_text()
        for target in re.findall(r'\[[^\]]*\]\((<[^>]*>|[^\s)]+)(?:\s+"[^"]*")?\)', without_code(content)):
            target = target.strip('<>')
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                continue
            link_count += 1
            resolved = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            if not resolved.exists():
                errors.append(f'{path.relative_to(root)}: broken link {target}')
            elif parsed.fragment and resolved.suffix == '.md' and unquote(parsed.fragment) not in anchors(resolved.read_text()):
                errors.append(f'{path.relative_to(root)}: missing heading {target}')
        if str(path.relative_to(root)) in PRIMARY:
            for script in re.findall(r'^```(?:bash|sh)\s*\n(.*?)^```\s*$', content, flags=re.M | re.S):
                blocks += 1
                result = subprocess.run(['bash', '-n'], input=script, text=True, capture_output=True)
                if result.returncode:
                    errors.append(f'{path.relative_to(root)}: Bash syntax: {result.stderr.strip()}')
            for relative in sorted(set(re.findall(r'\b((?:tools|tests)/[A-Za-z0-9_./-]+\.(?:py|sh))\b', content))):
                commands += 1
                if not (root / relative).is_file():
                    errors.append(f'{path.relative_to(root)}: missing documented tool {relative}')
    archived = 0
    for manifest in sorted((root / 'docs/archive').glob('*/manifest.json')):
        for relative, expected in json.loads(manifest.read_text())['files_sha256'].items():
            path = manifest.parent / relative
            archived += 1
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                errors.append(f'Archived bytes changed or missing: {path.relative_to(root)}')
    return dict(status='pass' if not errors else 'fail', primary_documents=list(PRIMARY),
                documents_checked=len(paths), local_links_checked=link_count,
                bash_blocks_syntax_checked=blocks, documented_tools_checked=commands,
                archive_files_hash_verified=archived, errors=errors,
                scope='Local links/headings, referenced tools, Bash syntax and immutable snapshot bytes; '
                      'commands were not executed; no external URL, GPU or inference validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional new validation JSON; refuses overwrite')
    args = parser.parse_args()
    result = check(ROOT)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
