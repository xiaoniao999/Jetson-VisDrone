"""Freeze reviewed quality/entry evidence only after real board preflight succeeds."""
from pathlib import Path
import json,hashlib
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';D=R/'full_model'
read=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ready=read(D/'READY_FOR_TERMINAL.json')
 for n,h in ready['host_files'].items():assert sha(P/n)==h,n
 assert read(R/'FULL_PREPARATION_ANALYSIS.json')['original_precision_gates_pass']
 assert read(R/'logs/full_actual_preflight.stdout')['status']=='actual_collection_preflight_pass'
 assert not(R/'logs/full_actual_preflight.stderr').read_text().strip()
 assert read(R/'ACTUAL_CLOCK_PROBE.json')['status']=='actual_CPU_observer_probe_pass'
 assert read(R/'FINITE_DOMAIN.json')['status']=='all_six_changed_paths_have_finite_Half_inputs_and_sums'
 parents={}
 for name,seal in [('modelopt_m19_20261031_v1','RESULT_FROZEN.json'),('modelopt_m8_20261031_v1','NATIVE_FROZEN.json'),('modelopt_m2_compact_20261031_v1','NATIVE_FROZEN.json')]:
  base=P/'outputs'/name;m=read(base/seal)
  for n,h in m['files_sha256'].items():assert sha(base/n)==h,n
  for group in ['public_sources_sha256','public_results_sha256']:
   for n,h in m.get(group,{}).items():assert sha(P/n)==h,n
  parents[name]=dict(seal=seal,sha256=sha(base/seal),verified_files=len(m['files_sha256']))
 core=read(D/'runner_identity.json')['source_sha256']
 for n,h in core.items():assert sha(P/n)==h,n
 files={}
 for folder in ['full_model','full_pull','logs','clock_probe_pull']:
  for f in sorted((R/folder).rglob('*')):
   if f.is_file()and '__pycache__'not in f.parts:files[str(f.relative_to(R))]=sha(f)
 for name in ['run_final.sh','run_build.sh','run_isolated_screen.sh','GRAPH_REVIEW.json','FINITE_DOMAIN.json','FULL_PREPARATION_ANALYSIS.json','QUALITY_INTERPRETATION.json','LAUNCH_SCREEN_REVIEW.json','ISOLATED_SCREEN_REVIEW.json','SCREEN_INTERFERENCE_REVIEW.json','ACTUAL_CLOCK_PROBE.json','TOOL_TESTS.json']:files[name]=sha(R/name)
 value=dict(status='fresh_both548_Graph_and_original_quality_gates_entry_qualified',files_sha256=files,parents_verified=parents,original_core_sha256=core,original_precision_gates_pass=True,formal_performance_pending=True,candidate_adopted=False,deployment_replaced=False)
 with(R/'FULL_QUALITY_FROZEN.json').open('x')as f:json.dump(value,f,indent=2)
 print('Quality/entry frozen:',len(files),'files;',parents)
if __name__=='__main__':main()
