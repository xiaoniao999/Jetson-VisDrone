"""Bounded C48 qualification and complete-prefix paired screening."""
from pathlib import Path
import argparse,json,hashlib,subprocess,os,time,statistics,re
read=lambda p:json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 with p.open('x')as f:json.dump(v,f,indent=2)
def main(r,phase):
 ready=read(r/'READY.json');plan=read(r/'PLAN.json')
 for n,h in ready['files'].items():assert sha(r/n)==h,n
 for n,h in ready['external'].items():assert sha(n)==h,n
 assert json.loads(subprocess.check_output([ready['property_probe']],text=True))==ready['device']
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:name=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
  except OSError:continue
  assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native'],'Other GPU work active'
 logs=r/'logs';logs.mkdir(exist_ok=True);build=r/'build';lib=build/'libm2_compact.so';env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
 def run(name,cmd):
  cmd=list(map(str,cmd));write(logs/(name+'.command.json'),cmd);start=time.time_ns()
  with(logs/(name+'.stdout')).open('x')as so,(logs/(name+'.stderr')).open('x')as se:q=subprocess.run(cmd,env=env,stdout=so,stderr=se,timeout=1800)
  write(logs/(name+'.execution.json'),dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,name;print(name+' pass',flush=True)
 if phase=='build':
  build.mkdir(exist_ok=False);run('compile',['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-arch=sm_87','-lineinfo','-Xptxas=-v','-shared','-Xcompiler=-fPIC','-I/usr/include/aarch64-linux-gnu',r/'source/residual_pack.cu','-lnvinfer','-lnvinfer_plugin','-o',lib]);env['LD_PRELOAD']+=':'+str(lib)
  for c in plan['cases']:
   name=f'oracle_{c["index"]}_candidate';run(name,[ready['builder'],r/'graphs'/(name+'.onnx'),build/name,','.join(['chw32']*len(c['inputs'])),'chw32'])
  write(build/'COMPLETE.json',dict(library_sha256=sha(lib),engines={str(p.relative_to(build)):sha(p)for p in build.glob('*/model.engine')}));return
 done=read(build/'COMPLETE.json');assert sha(lib)==done['library_sha256']
 for n,h in done['engines'].items():assert sha(build/n)==h
 env['LD_PRELOAD']+=':'+str(lib)
 if phase=='exhaustive':
  out=r/'exhaustive';out.mkdir(exist_ok=False);records=[]
  for row in plan['exhaustive_records']:
   idx=row['case'];name=f'case{idx}_chunk{row["chunk"]+1}';d=out/name;d.mkdir()
   for label,engine in [('reference',plan['oracle_reference_engines'][str(idx)]['path']),('candidate',build/f'oracle_{idx}_candidate/model.engine')]:
    run(name+'_'+label,[ready['checker'],engine,row['input_dir'],d/label]);assert sha(d/(label+'.cls.bin'))==row['expected']['sha256'],(name,label)
   records.append(dict(case=idx,chunk=row['chunk'],input_dir=row['input_dir'],output_sha256=row['expected']['sha256'],all_physical_bytes_exact=True))
  write(out/'COMPLETE.json',dict(status='all_finite_Half_by_all_INT8_exact_including_padding',unique_pairs_per_scale=63488*256,records=records));return
 if phase=='neighborhood':
  assert read(r/'exhaustive/COMPLETE.json')['status']=='all_finite_Half_by_all_INT8_exact_including_padding';out=r/'neighborhood';out.mkdir(exist_ok=False)
  run('neighborhood_reference',[ready['builder'],r/'graphs/neighborhood_reference.onnx',out/'reference','linear','chw32',plan['timing_cache']['path'],r/'patch.tsv','--new-graph-keys'])
  run('neighborhood_candidate',[ready['builder'],r/'graphs/neighborhood_candidate.onnx',out/'candidate','linear','chw32',out/'reference/timing.cache',r/'empty.tsv','--new-graph-keys'])
  rows=[]
  for mode in ['generated','real']:
   d=out/mode;d.mkdir();fixture=Path(plan['fixtures'][mode]['path']).parent
   for label in ['reference','candidate']:run(mode+'_'+label,[ready['checker'],out/label/'model.engine',fixture,d/label])
   a=d/'reference.cls.bin';b=d/'candidate.cls.bin';assert a.stat().st_size==b.stat().st_size==4*384*80*80 and sha(a)==sha(b),mode;rows.append(dict(mode=mode,sha256=sha(a),elements=a.stat().st_size))
  write(out/'NUMERIC_COMPLETE.json',dict(rows=rows,engines={l:sha(out/l/'model.engine')for l in ['reference','candidate']},all19Conv_review_pending=True));return
 assert phase=='screen';assert read(r/'NATIVE_REVIEW.json')['eligible_for_screen'];out=r/'screen';out.mkdir(exist_ok=False);rows=[]
 for i,label in enumerate(['reference','candidate','candidate','reference']*2+['profile_reference','profile_candidate'],1):
  prof=label.startswith('profile_');name=f'{i:02d}_{label}';label=label.removeprefix('profile_');d=out/name;d.mkdir();cmd=['/usr/bin/trtexec','--loadEngine='+str(r/f'neighborhood/{label}/model.engine'),'--loadInputs=images:'+plan['fixtures']['real']['path'],'--noDataTransfers','--infStreams=1','--warmUp=1000','--duration='+('0'if prof else'5'),'--iterations='+('100'if prof else'400'),'--avgRuns=100','--exportTimes='+str(d/'times.json')]
  if prof:cmd+=['--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json')]
  run(name,cmd);assert '&&&& PASSED TensorRT.trtexec'in(logs/(name+'.stdout')).read_text();vals=[v['computeMs']for v in read(d/'times.json')];row=dict(id=name,label=label,profile=prof,mean_ms=statistics.mean(vals),samples=len(vals));rows.append(row);print(json.dumps(row),flush=True)
 write(out/'COMPLETE.json',dict(rows=rows,formal_resources_qualified=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','exhaustive','neighborhood','screen']);p.add_argument('--study',type=Path,required=True);a=p.parse_args();main(a.study.resolve(),a.phase)
