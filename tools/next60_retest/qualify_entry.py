"""Stage bound metadata and check actual board assets and CPU observer, no inference."""
from pathlib import Path
import hashlib,json,shlex,subprocess

P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_retest_20261031_v1';D=R/'full_model'
B=Path('/home/zhang/Jetson-VisDrone');BD=B/'outputs/modelopt_next60_retest_20261031_v1/full_model'
SSH=['ssh','-F','/dev/null','-S','/tmp/jetson-visdrone-modelopt.sock','-o','BatchMode=yes']
HOST='zhang@192.168.50.2'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def logged(name,cmd,timeout=90):
    with(R/'logs'/f'{name}.stdout').open('x')as out,(R/'logs'/f'{name}.stderr').open('x')as err:
        q=subprocess.run(cmd,stdout=out,stderr=err,timeout=timeout)
    assert q.returncode==0,(name,q.returncode)

def main():
    ready=read(D/'READY_FOR_TERMINAL.json')
    for n,h in ready['host_files'].items():assert sha(P/n)==h,n
    (R/'logs').mkdir(exist_ok=True)
    names=R/'logs/board_stage_files.txt'
    with names.open('x')as f:f.write('\n'.join(sorted(set(ready['board_files'])|{'READY_FOR_TERMINAL.json'}))+'\n')
    logged('stage_entry',['rsync','-a','--files-from='+str(names),'-e',shlex.join(SSH),str(D)+'/',HOST+':'+str(BD)+'/'])
    logged('host_entry_preflight',['bash',str(R/'run_final.sh'),'--preflight-only'])
    env={'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENCV_FOR_THREADS_NUM':'4','LD_PRELOAD':read(D/'runtime_extensions.json')['LD_PRELOAD']}
    prefix='cd '+shlex.quote(str(B))+' && test ! -e '+shlex.quote(str(BD/'measurement'))+' && env '+shlex.join([k+'='+v for k,v in env.items()])+' '
    cmd=['python3',str(BD/'measurement_callers/modelopt_next60_full_study.py'),'--project',str(B),'--study',str(BD),'--preflight-only']
    logged('full_actual_preflight',SSH+[HOST,prefix+shlex.join(cmd)])
    assert read(R/'logs/full_actual_preflight.stdout')['status']=='actual_collection_preflight_pass'
    code='from pathlib import Path; import sys,json; sys.path.insert(0,'+repr(str(BD/'measurement_callers'))+'); from modelopt_m4_recovery_support import probe_observer; print(json.dumps(probe_observer(Path('+repr(str(BD))+'))))'
    logged('actual_clock_probe',SSH+[HOST,prefix+shlex.join(['python3','-c',code])])
    probe=read(R/'logs/actual_clock_probe.stdout');assert probe['status']=='actual_CPU_observer_probe_pass'
    source=Path(probe['directory']);assert source.parent==BD/'observer_probes'and source.name.startswith('probe_')
    logged('clock_probe_retrieve',['rsync','-a','-e',shlex.join(SSH),HOST+':'+str(source)+'/',str(R/'clock_probe_pull')+'/'])
    assert read(R/'clock_probe_pull/result.json')==probe
    rows=[json.loads(s)for s in(R/'clock_probe_pull/clock_observation/samples.jsonl').read_text().splitlines()]
    assert len(rows)>=2 and(R/'clock_probe_pull/clock_observation/FINISHED.txt').is_file()
    assert all(x['raw_before_ns']<=x['raw_after_ns']for x in rows)
    ntp=[v for x in rows for v in x.get('ntp_properties',{}).values()]
    assert len(ntp)>=2 and all(x['returncode']==0 for x in ntp)
    assert probe['script_sha256']==sha(D/'measurement_callers/modelopt_clock_observer.py')
    with(R/'ACTUAL_CLOCK_PROBE.json').open('x')as f:json.dump(probe,f,indent=2)
    print(json.dumps(dict(preflight=read(R/'logs/full_actual_preflight.stdout'),clock_probe=probe),indent=2))

if __name__=='__main__':main()
