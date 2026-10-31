"""Seal finished evidence, sources and original application identity; never deploy."""
from pathlib import Path
import json,hashlib
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1'
read=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 assert read(R/'WORK_STATE.json')['status']=='finished'
 assert sha(R/'formal_pull/review/summary.json')==sha(R/'full_host_review/summary.json')==sha(R/'full_review_independent/summary.json')
 core=read(R/'full_model/runner_identity.json')['source_sha256']
 for n,h in core.items():assert sha(P/n)==h,n
 for n,h in read(R/'FULL_QUALITY_FROZEN.json')['files_sha256'].items():assert sha(R/n)==h,n
 files={str(f.relative_to(R)):sha(f)for f in sorted(R.rglob('*'))if f.is_file()and '__pycache__'not in f.parts}
 sources=[*list((P/'tools/next60').glob('*.py')),P/'tools/next60/final_launcher.sh',P/'tools/modelopt_next60_full_study.py',P/'tools/modelopt_next60_quality_review.py',P/'tests/modelopt_next60_full_test.py',P/'tests/modelopt_next60_launcher_test.py']
 results=[P/'docs/results/modelopt-next60-full-2026-10-31.json']
 result=dict(status='finished_next60_research_result_frozen',files_sha256=files,public_sources_sha256={str(f.relative_to(P)):sha(f)for f in sources},public_results_sha256={str(f.relative_to(P)):sha(f)for f in results},original_core_sha256=core,application_deployed=False)
 with(R/'RESULT_FROZEN.json').open('x')as f:json.dump(result,f,indent=2)
 print('Frozen',len(files),'files',len(sources),'sources')
if __name__=='__main__':main()
