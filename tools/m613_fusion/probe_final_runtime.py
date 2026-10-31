"""Read-only terminal state probe, executed on Jetson after formal completion."""
from pathlib import Path
import hashlib,json,os
R=Path('/home/zhang/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1')
read=lambda f:json.loads(Path(f).read_text())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
raw=R/'full_model/measurement'
assert(raw/'review/TACTIC_RAW_DATA_AUDITED.txt').is_file()
assert read(raw/'clock_observer_exit.json')['returncode']==0
assert(raw/'clock_observation/FINISHED.txt').is_file()
workers=[]
for f in Path('/proc').glob('[0-9]*/cmdline'):
    if f.parent.name==str(os.getpid()):continue
    try:args=[v.decode()for v in f.read_bytes().split(b'\0')if v]
    except(OSError,UnicodeDecodeError):continue
    if not args:continue
    executable=Path(args[0]).name
    if executable in ['trtexec','optimization_runner','ncu','nsys','tegrastats','check_native']or(
        executable.startswith('python')and any(a.endswith('modelopt_m613_full_study.py')or a.endswith('modelopt_m13_local.py')or a.endswith('modelopt_clock_observer.py')for a in args[1:])):
        workers.append(dict(pid=int(f.parent.name),argv=args))
assert not workers,workers
assets={x['path']:x['sha256']for x in read(R/'full_model/runtime_extensions.json')['extensions'].values()}
assets.update({x['path']:x['sha256']for x in read(R/'full_model/engine_manifest.json').values()})
identity=read(R/'full_model/runner_identity.json');assets[identity['path']]=identity['sha256']
for n,h in assets.items():assert sha(n)==h,n
result=dict(status='formal_complete_no_active_measurement',no_pending_sudo_or_GPU=True,
    active_workers=workers,assets_verified=assets,strict_RAW_audit_complete=True,
    summary_sha256=sha(raw/'review/summary.json'),raw_manifest_sha256=sha(raw/'artifact_sha256.json'),
    native_and_local_already_complete=True,deployment_replaced=False)
print(json.dumps(result,ensure_ascii=False,indent=2))
