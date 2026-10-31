"""Two bounded, identity-checked NCU reports to locate the direct-window bottleneck."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,threading,time
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def write(f,v):
    with Path(f).open('x')as s:json.dump(v,s,indent=2);s.write('\n')
def preflight(r):
    p=read(r/'counters_input/PLAN.json');assert p['labels']==['reference','candidate'] and p['launch_count_per_report']==1
    assert not(r/'counters').exists(),'Already started; inspect instead of restarting'
    for n,h in p['assets'].items():assert sha(n)==h,n
    assert read(r/'screen/COMPLETE.json')['assets_unchanged'] and read(r/'native/COMPLETE.json')['all_i8_exact']
    assert json.loads(subprocess.check_output([p['property_probe']],text=True))==p['device']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert name not in ['trtexec','ncu','nsys','optimization_runner','check_native','direct5_probe','p3_cache_builder'],'Other GPU process active'
    return p
def run(r):
    plan=preflight(r);subprocess.run(['sudo','-n','true'],check=True)
    out=r/'counters';out.mkdir(exist_ok=False);write(out/'plan.json',plan);stop=threading.Event();auth=[]
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    thread=threading.Thread(target=keep,daemon=True);thread.start();rows=[]
    try:
        for label in plan['labels']:
            assert not auth,'Sudo expired';case=out/label;case.mkdir();(case/'passes').mkdir()
            # check_native uses NVTX alone, unlike older check_cv2 which calls
            # cudaProfilerStart. Enable profiling, then restrict it to one NVTX launch.
            cmd=['sudo','-n','/usr/bin/env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENCV_FOR_THREADS_NUM=4','LC_ALL=C','LC_MESSAGES=C','/usr/bin/timeout','--signal=TERM','--kill-after=10s','240s',plan['ncu'],'--config-file','off','--target-processes','all','--target-processes-filter','check_native','--devices','0','--replay-mode','application','--app-replay-mode','strict','--app-replay-match','grid','--clock-control','none','--pipeline-boost-state','dynamic','--cache-control','none','--profile-from-start','yes','--launch-count','1','--section','LaunchStats','--nvtx','--nvtx-include','P3Diagnostic/','--kernel-name-base','demangled','--rename-kernels','off','--import-sass','on','--export',str(case/'report'),'--metrics',','.join(plan['metrics']),'/bin/bash',str(r/f'counters_input/{label}.sh')]
            write(case/'command.json',cmd);start=time.time_ns();print('NCU '+label+' (one selected launch; application replay)',flush=True)
            with(case/'stdout.log').open('xb')as so,(case/'stderr.log').open('xb')as se:
                # Keep the controlling terminal: sudo caches authentication per TTY.
                # The inner GNU timeout already bounds the privileged NCU process tree.
                q=subprocess.run(cmd,stdout=so,stderr=se,timeout=270)
            write(case/'execution.json',dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,label
            assert (case/'report.ncu-rep').is_file(),'No NCU report: inspect profiling scope before any restart'
            export=['python3',str(r/'counters_input/export_ncu_report.py'),'--report',str(case/'report.ncu-rep'),'--output',str(case/'canonical'),'--module-dir',plan['module_dir'],'--metrics',','.join(plan['metrics'])]
            write(case/'export_command.json',export)
            with(case/'export.stdout').open('xb')as so,(case/'export.stderr').open('xb')as se:subprocess.run(export,stdout=so,stderr=se,check=True,timeout=60)
            result=read(case/'canonical/report_api.json');assert result['action_count']==1 and not result['missing_requested_metrics']
            row=result['records'][0];assert any('P3Diagnostic'in d['ranges']for d in row['nvtx_domains'])
            if label=='candidate':assert 'direct5::implicit5(' in row['kernel_name'] and row['nvtx_layer']=='/model.5/DirectWindowConv'
            else:assert 'sm80_xmma_fprop' in row['kernel_name'] and '/model.5/conv/Conv' in row['nvtx_layer']
            outputs=list((case/'passes').glob('*/out.cls.bin'));assert outputs
            for f in outputs:assert sha(f)==plan['expected_output_sha256'],'Replay output changed'
            row['passes_verified']=len(outputs);rows.append(dict(label=label,record=row))
        assert all(sha(n)==h for n,h in plan['assets'].items())
        assert json.loads(subprocess.check_output([plan['property_probe']],text=True))==plan['device']
        write(out/'COMPLETE.json',dict(status='two_same_shape_hardware_reports_collected',rows=rows,formal_timing_or_model_adoption=False))
    finally:
        stop.set();thread.join(5);write(out/'auth_errors.json',auth)
    assert not auth
    write(out/'artifact_sha256.json',{str(f.relative_to(out)):sha(f)for f in sorted(out.rglob('*'))if f.is_file()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    if a.preflight_only:
        x=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets=len(x['assets']),no_gpu=True,no_sudo=True)))
    else:run(a.study.resolve())
