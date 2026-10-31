"""Execute only the user-approved, stat-bound local TSV; no recursive deletion."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,os,stat,sys,time
P=Path('/home/zls/workspace/Jetson-VisDrone');ROOT=P/'outputs';META=P/'docs/results/outputs-records-retention-2026-10-29.json';R=P/'docs/results/outputs-cleanup-2026-10-29';ACTIVE=ROOT/'modelopt_conv1_20261029_v1'
read=lambda f:json.loads(Path(f).read_text())
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as a:
  while b:=a.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def snap(f):
 s=f.lstat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_mode,s.st_nlink,s.st_blocks*512]
def identity(x):return [int(x['device']),int(x['inode']),int(x['bytes']),int(x['mtime_ns'])]
def parse(row):
 f=Path(row['path']);parts=f.parts
 assert not f.is_absolute() and '..' not in parts and len(parts)>2 and parts[0]=='outputs',row
 assert parts[1]!='modelopt_conv1_20261029_v1',row
 k=row['kind'];assert k in ['historical_tensor_bin','historical_tensor_npy','download_cache','python_bytecode'],row
 if k=='historical_tensor_bin':assert f.suffix=='.bin' and 'env' not in parts,row
 if k=='historical_tensor_npy':assert f.suffix=='.npy' and 'env' not in parts,row
 if k=='download_cache':assert 'pipcache' in parts,row
 if k=='python_bytecode':assert '__pycache__' in parts and f.suffix=='.pyc',row
 return P/f
def load():
 m=read(META);assert Path(m['root'])==ROOT
 t=P/m['plan_tsv'];assert sha(t)==m['plan_sha256']
 with t.open() as a:rows=list(csv.DictReader(a,delimiter='\t'))
 assert len(rows)==m['planned_files'] and len({x['path'] for x in rows})==len(rows)
 for x in rows:parse(x)
 return m,rows

def protected(m):
 files={P/x['path'] for x in m['protected_files']};dirs=[ACTIVE,ROOT/'pipeline_assets',ROOT/'image_inputs']
 for base,ds,ns in os.walk(ROOT,followlinks=False):
  for n in list(ds)+ns:
   f=Path(base)/n
   if not f.is_symlink():continue
   try:t=f.resolve(strict=True)
   except (OSError,RuntimeError):continue
   if not t.is_relative_to(ROOT):continue
   if t.is_dir():dirs.append(t)
   else:files.add(t)
  ds[:]=[n for n in ds if not (Path(base)/n).is_symlink()]
 # Current local/board asset references, including dictionary-key paths.
 def walk(v):
  if isinstance(v,dict):
   for k,w in v.items():yield str(k);yield from walk(w)
  elif isinstance(v,list):
   for w in v:yield from walk(w)
  elif isinstance(v,str):yield v
 for f in ACTIVE.rglob('*.json'):
  if f.is_symlink():continue
  try:obj=read(f)
  except (ValueError,OSError):continue
  for s in walk(obj):
   s=s.replace('/home/zhang/Jetson-VisDrone/','/home/zls/workspace/Jetson-VisDrone/')
   if s.startswith(str(ROOT)+'/') and '\n' not in s:
    t=Path(s)
    if t.is_file():files.add(t.resolve())
 return files,dirs

def preflight():
 m,rows=load();files,dirs=protected(m);eligible=[];skipped=[]
 for x in rows:
  f=parse(x);reason=None
  try:
   s=snap(f)
   if not stat.S_ISREG(s[4]) or f.resolve()!=f:reason='not_plain_file_or_symlink_path'
   elif s[:4]!=identity(x):reason='changed_since_approved_plan'
   elif f in files or any(f==d or f.is_relative_to(d) for d in dirs):reason='current_dependency_or_protected_input'
  except FileNotFoundError:reason='already_absent'
  if reason:skipped.append(dict(path=x['path'],reason=reason))
  else:eligible.append(x)
 return m,rows,eligible,skipped,files,dirs

def main():
 m,rows,eligible,skipped,files,dirs=preflight()
 summary=dict(status='preflight_pass',planned=len(rows),eligible=len(eligible),eligible_allocated_bytes=sum(int(x['allocated_bytes']) for x in eligible),skipped=skipped,protected_paths=len(files),protected_directories=len(dirs),no_recursive_delete=True,no_board_access=True)
 if '--preflight' in sys.argv:
  print(json.dumps(summary,ensure_ascii=False));return
 assert '--execute-approved-plan' in sys.argv
 assert not (R/'COMPLETE.json').exists(),'Cleanup already complete; do not repeat'
 R.mkdir(exist_ok=False)
 (R/'preflight.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
 (R/'user_authorization.json').write_text(json.dumps(dict(date='2026-10-29',instruction='删除了吧',scope='Previously reviewed local TSV only; exclude changed files and current dependencies'),ensure_ascii=False,indent=2)+'\n')
 (R/'cleanup.py').write_text(Path(__file__).read_text())
 (R/'approved-plan.tsv').write_bytes((P/m['plan_tsv']).read_bytes())
 targets={x['path'] for x in eligible};retained={};all_paths=[]
 # A metadata inventory of retained output files, excluding active work and derived bytecode.
 for base,ds,ns in os.walk(ROOT,followlinks=False):
  ds[:]=[n for n in ds if not (Path(base)/n).is_symlink() and Path(base)/n!=ACTIVE]
  for name in ns:
   f=Path(base)/name;n=str(f.relative_to(P))
   if n in targets or f.is_symlink() or '__pycache__' in f.parts:continue
   try:retained[n]=snap(f)
   except FileNotFoundError:pass
 (R/'retained_before.json').write_text(json.dumps(retained,ensure_ascii=False)+'\n')
 # Preserve hashes for the current Engine/graph/libraries and original core sources.
 critical={};parent=read(ACTIVE/'selected_parent.json')
 candidates=[ROOT/'modelopt_fp16_family_20261029_v1/full_quality_qualified/graph/model.onnx',Path(parent['engine_path_on_board'].replace('/home/zhang/Jetson-VisDrone/','/home/zls/workspace/Jetson-VisDrone/'))]
 candidates += [Path(v['path'].replace('/home/zhang/Jetson-VisDrone/','/home/zls/workspace/Jetson-VisDrone/')) for v in parent['runtime_extensions']['extensions'].values()]
 candidates += [P/n for n in read(ACTIVE/'original_runner_identity.json')['source_sha256']]
 for f in candidates:
  if f.is_file():critical[str(f.relative_to(P))]=sha(f)
 (R/'critical_before.json').write_text(json.dumps(critical,ensure_ascii=False,indent=2)+'\n')
 before=os.statvfs(ROOT);deleted=0;freed=0;logical=0;by_kind=Counter();by_study=Counter();errors=[]
 m['execution'].update(status='user_authorized_execution_started',user_decision='删除了吧',delete_authorized=True,files_deleted=0,receipt=str(R.relative_to(P)))
 META.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
 with (R/'deleted.jsonl').open('x') as log:
  for x in eligible:
   f=parse(x)
   try:
    s=snap(f)
    if s[:4]!=identity(x) or not stat.S_ISREG(s[4]) or f.resolve()!=f:
     skipped.append(dict(path=x['path'],reason='changed_before_unlink'));continue
    # One exact approved file at a time; no tree/wildcard removal.
    f.unlink()
    record=dict(path=x['path'],kind=x['kind'],bytes=s[2],allocated_bytes=s[6],device=s[0],inode=s[1],mtime_ns=s[3])
    log.write(json.dumps(record,ensure_ascii=False)+'\n');deleted+=1;freed+=s[6] if s[5]==1 else 0;logical+=s[2];by_kind[x['kind']]+=1;by_study[Path(x['path']).parts[1]]+=1
    if deleted%5000==0:log.flush();print(json.dumps(dict(deleted=deleted,unlinked_GiB=round(freed/2**30,3))),flush=True)
   except OSError as e:errors.append(dict(path=x['path'],error=str(e)))
  log.flush();os.fsync(log.fileno())
 missing=[];changed=[]
 for n,s in retained.items():
  f=P/n
  if not f.exists():missing.append(n)
  elif snap(f)!=s:changed.append(n)
 critical_bad=[]
 for n,h in critical.items():
  if not (P/n).is_file() or sha(P/n)!=h:critical_bad.append(n)
 with (R/'deleted.jsonl').open() as a:remaining=[x['path'] for line in a for x in [json.loads(line)] if (P/x['path']).exists()]
 after=os.statvfs(ROOT)
 result=dict(status='complete' if not errors and not missing and not changed and not critical_bad and not remaining else 'completed_with_review_required',user_instruction='删除了吧',planned_files=len(rows),deleted_files=deleted,deleted_logical_bytes=logical,estimated_released_allocated_bytes=freed,filesystem_available_before=before.f_bavail*before.f_frsize,filesystem_available_after=after.f_bavail*after.f_frsize,filesystem_available_delta=(after.f_bavail*after.f_frsize)-(before.f_bavail*before.f_frsize),deleted_by_kind=dict(by_kind),deleted_by_study=dict(by_study),skipped=skipped,errors=errors,retained_file_count=len(retained),retained_missing=missing,retained_metadata_changes=changed,critical_files_sha256_verified=len(critical),critical_failures=critical_bad,deleted_files_reappeared=remaining,no_recursive_deletion=True,no_board_access=True,old_frozen_manifests_unchanged_historical=True)
 (R/'COMPLETE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 m['execution'].update(status=result['status'],files_deleted=deleted,estimated_released_allocated_bytes=freed,receipt=str((R/'COMPLETE.json').relative_to(P)),require_new_explicit_instruction=False)
 META.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
 for study,count in by_study.items():
  f=ROOT/study/'DATA_RETENTION_NOTICE.json';assert not f.exists(),f
  f.write_text(json.dumps(dict(date='2026-10-29',status='historical_raw_tensors_pruned_by_user_request',deleted_files=count,receipt=str((R/'COMPLETE.json').relative_to(P)),full_original_bytewise_replay_available=False,retained_experiment_records=True,original_frozen_manifests='Historical success/failure at collection time; declared pruned paths are not current integrity acceptance.'),ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ['deleted_by_study','skipped','retained_metadata_changes']},ensure_ascii=False),flush=True)
 assert not errors and not missing and not changed and not critical_bad and not remaining,result
if __name__=='__main__':main()
