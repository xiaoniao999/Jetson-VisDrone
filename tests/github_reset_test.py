#!/usr/bin/env python3
"""Exercise the destructive-history script only against disposable local repositories."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
GIT = shutil.which('git')


def run(args, cwd, env=None, ok=True):
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    if ok and result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result


def main():
    with tempfile.TemporaryDirectory(prefix='jetson_visdrone reset test ') as directory:
        root = Path(directory)
        remote, seed, local = (root / name for name in ('remote.git', 'seed', 'local'))
        run([GIT, 'init', '--bare', str(remote)], root)
        for repo in (seed, local):
            run([GIT, 'init', '-b', 'main', str(repo)], root)
            run([GIT, 'config', 'user.name', 'Disposable Test'], repo)
            run([GIT, 'config', 'user.email', 'test@example.invalid'], repo)
            (repo / 'README').write_text(repo.name)
            run([GIT, 'add', '.'], repo)
            run([GIT, 'commit', '-m', repo.name], repo)
        run([GIT, 'branch', 'legacy'], seed)
        run([GIT, 'tag', '-a', 'old-tag', '-m', 'Old test tag'], seed)
        run([GIT, 'push', str(remote), 'main', 'legacy', '--tags'], seed)
        run([GIT, '--git-dir', str(remote), 'symbolic-ref', 'HEAD', 'refs/heads/main'], root)
        (local / 'tools').mkdir()
        shutil.copy2(PROJECT / 'tools/reset_github_history.sh', local / 'tools')
        run([GIT, 'add', '.'], local)
        run([GIT, 'commit', '--amend', '--no-edit'], local)
        run([GIT, 'remote', 'add', 'origin', 'https://github.com/xiaoniao999/Jetson-VisDrone.git'], local)
        binary = root / 'bin'
        binary.mkdir()
        wrapper = binary / 'git'
        wrapper.write_text('''#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
if args[:2] == ['remote', 'get-url'] and args[-1] == 'origin':
    print('https://github.com/xiaoniao999/Jetson-VisDrone.git'); raise SystemExit(0)
args = [os.environ['TEST_REMOTE'] if a == 'origin' else a for a in args]
os.execv(os.environ['TEST_GIT'], [os.environ['TEST_GIT'], *args])
''')
        wrapper.chmod(0o755)
        env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'],
                   TEST_REMOTE=str(remote), TEST_GIT=GIT, GIT_TERMINAL_PROMPT='0')

        def refs():
            return run([GIT, 'ls-remote', '--heads', '--tags', str(remote)], root).stdout

        before = refs()
        command = ['bash', 'tools/reset_github_history.sh']
        preview = run(command, local, env)
        assert 'PREVIEW ONLY' in preview.stdout and refs() == before
        # A server rejection must not partially overwrite main or remove tags.
        hook = remote / 'hooks/pre-receive'
        hook.write_text('#!/bin/sh\nexit 1\n')
        hook.chmod(0o755)
        failed = run([*command, '--apply'], local, env, ok=False)
        assert failed.returncode != 0 and refs() == before
        hook.unlink()
        applied = run([*command, '--apply'], local, env)
        head = run([GIT, 'rev-parse', 'HEAD'], local).stdout.strip()
        assert refs().strip() == head + '\trefs/heads/main'
        assert 'PASS:' in applied.stdout
        assert run([GIT, 'rev-list', '--all', '--count'], local).stdout.strip() == '1'
        (local / 'uncommitted').write_text('dirty')
        assert run([*command, '--apply'], local, env, ok=False).returncode != 0
    print('PASS: disposable local remote reset: preview, atomic rejection, branch/tag removal, '
          'single-root publication and dirty-tree refusal; no GitHub access')


if __name__ == '__main__':
    main()
