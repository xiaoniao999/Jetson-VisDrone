"""Seal the completed requested repeat, retaining the original failed acceptance."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_retest_20261031_v1'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert read(R/'WORK_STATE.json')['status']=='finished'
    assert read(R/'logs/process_exit_check.json')['status']=='finished'
    assert sha(R/'formal_pull/review/summary.json')==sha(R/'full_host_review/summary.json')==sha(R/'full_review_independent/summary.json')
    entry=read(R/'ENTRY_FROZEN.json')
    for n,h in entry['files_sha256'].items():assert sha(R/n)==h,n
    for n,h in entry['host_entry_files_sha256'].items():assert sha(P/n)==h,n
    core=read(R/'full_model/runner_identity.json')['source_sha256']
    for n,h in core.items():assert sha(P/n)==h,n
    files={str(f.relative_to(R)):sha(f)for f in sorted(R.rglob('*'))if f.is_file()and '__pycache__'not in f.parts}
    sources=[*sorted((P/'tools/next60_retest').glob('*.py')),P/'tests/modelopt_next60_retest_launcher_test.py']
    result=P/'docs/results/modelopt-next60-retest-2026-10-31.json'
    data=dict(status='finished_user_requested_retest_frozen',files_sha256=files,public_sources_sha256={str(f.relative_to(P)):sha(f)for f in sources},public_results_sha256={str(result.relative_to(P)):sha(result)},original_core_sha256=core,old_result_retained=True,deployment_replaced=False)
    with(R/'RESULT_FROZEN.json').open('x')as f:json.dump(data,f,indent=2)
    print('Frozen',len(files),'files;',len(sources),'sources; original27 application files unchanged.')
if __name__=='__main__':main()
