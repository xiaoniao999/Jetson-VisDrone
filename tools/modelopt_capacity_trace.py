#!/usr/bin/env python3
"""Short, explicitly instrumented timelines; never used as capacity baselines."""
import csv
import io
import shutil
import subprocess
from pathlib import Path
import fp16_engine_profile as fp
from modelopt_capacity import reconcile

def choose_specs(plan,root):
    grouped={}
    for spec in plan['rounds']:
        d=root/spec['id']/'session'
        with (d/'batches.csv').open() as f:result=reconcile(fp.read(d/'summary.json'),list(csv.DictReader(f)))
        key=(spec['label'],spec['batch'],spec['contexts'])
        item=grouped.setdefault(key,dict(spec=spec,images=0,duration_ms=0,eligible=spec['quality_pass']))
        item['images']+=result['images'];item['duration_ms']+=result['duration_ms']
        item['eligible']=item['eligible'] and not result['strict_interval_failures']
    baseline=grouped[('fresh_fp16',1,1)]['spec'];chosen=[baseline]
    eligible=[v for v in grouped.values() if v['eligible']]
    if eligible:
        best=max(eligible,key=lambda v:v['images']/v['duration_ms'])['spec']
        if (best['label'],best['batch'],best['contexts'])!=('fresh_fp16',1,1):chosen.append(best)
    return chosen

def collect_traces(plan,root,monitored):
    nsys=shutil.which('nsys');result=dict(scope='Separate instrumented startup/warmup/short loop; not formal capacity or video latency',
        selection='FP16 batch1 context1 and highest whole-wall throughput among quality-eligible configurations with clean intervals',
        cuda_graph=False,trace_sampling='CUDA/NVTX only; CPU sampling and context-switch tracing disabled',traces=[])
    if not nsys:
        result['status']='nsys_unavailable';fp.write_json(root/'nsight_review.json',result);return
    result['nsys_binary_sha256']=fp.sha256(Path(nsys).resolve())
    version=subprocess.run([nsys,'--version'],capture_output=True,text=True)
    result['version']=dict(returncode=version.returncode,stdout=version.stdout,stderr=version.stderr)
    for spec in choose_specs(plan,root):
        name=f"trace_{spec['label']}_b{spec['batch']}_c{spec['contexts']}";d=root/name
        # The same runner supports shorter diagnostic loops, explicitly outside the formal audit.
        application=[spec['command'][0],spec['engine'],str(d/'session'),'--batch',str(spec['batch']),
            '--contexts',str(spec['contexts']),'--input',spec['command'][spec['command'].index('--input')+1],
            '--duration-ms','1000','--min-jobs','100','--warmup-ms','1000','--nvtx','detailed']
        command=[nsys,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
            '--force-overwrite=false','--output='+str(d/'timeline'),*application]
        item=dict(id=name,label=spec['label'],batch=spec['batch'],contexts=spec['contexts'],
            quality_pass=spec['quality_pass'],command=command,reports={})
        print('Separate Nsight diagnostic:',name,flush=True)
        try:
            monitored(command,d)
            report=d/'timeline.nsys-rep'
            if not report.is_file():raise RuntimeError('Nsight did not produce a report')
            sqlite=d/'timeline.sqlite';source=report;commands=[]
            for kind in ['cuda_api_sum','cuda_gpu_kern_sum','cuda_gpu_trace','cuda_kern_exec_trace']:
                export=[nsys,'stats','--quiet','--report',kind,'--format','csv']
                if source==report:export+=['--force-export=true','--sqlite',str(sqlite)]
                export.append(str(source));commands.append(export)
                with (d/(kind+'.csv')).open('w') as out,(d/(kind+'.errors.txt')).open('w') as err:
                    code=subprocess.run(export,stdout=out,stderr=err).returncode
                rows=list(csv.reader(io.StringIO((d/(kind+'.csv')).read_text())))
                item['reports'][kind]=dict(returncode=code,csv_rows=len(rows),file=kind+'.csv')
                if code or len(rows)<2:raise RuntimeError('Missing CUDA records in '+kind)
                source=sqlite
            fp.write_json(d/'export_commands.json',commands)
            item['status']='cuda_records_exported'
            item['resources']=fp.diagnostic_resources(d,fp.read(d/'execution.json'))
        except Exception as error:
            # Tool/runtime compatibility is not inferred from executable presence or an empty report.
            item['status']='trace_unverified';item['error']=str(error)
        result['traces'].append(item)
        fp.write_json(d/'diagnostic_review.json',item)
    result['status']='cuda_records_exported' if all(v['status']=='cuda_records_exported' for v in result['traces']) else 'trace_capability_gap'
    fp.write_json(root/'nsight_review.json',result)
