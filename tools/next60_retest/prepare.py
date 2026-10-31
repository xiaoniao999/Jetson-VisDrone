"""Prepare one explicitly requested repeat with unchanged engines and protocol."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys

P=Path(__file__).resolve().parents[2]
OLD='modelopt_next60_20261031_v1';NEW='modelopt_next60_retest_20261031_v1'
S=P/'outputs'/OLD;R=P/'outputs'/NEW;D=R/'full_model'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    with p.open('x')as f:json.dump(v,f,ensure_ascii=False,indent=2)

def main():
    seal=read(S/'RESULT_FROZEN.json')
    for n,h in seal['files_sha256'].items():assert sha(S/n)==h,n
    for group in ['public_sources_sha256','public_results_sha256','original_core_sha256']:
        for n,h in seal[group].items():assert sha(P/n)==h,n
    assert read(S/'WORK_STATE.json')['status']=='finished'
    R.mkdir(exist_ok=False);D.mkdir();(R/'logs').mkdir()
    prior=read(S/'full_model/READY_FOR_TERMINAL.json')
    for n,h in prior['board_files'].items():
        src=S/'full_model'/n;assert sha(src)==h
        dst=D/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(dst)==h
    launcher=(S/'run_final.sh').read_text();assert launcher.count(OLD)==1
    (R/'run_final.sh').write_text(launcher.replace(OLD,NEW));(R/'run_final.sh').chmod(0o755)
    helper=P/'tools/next60_retest/qualify_entry.py';assert not helper.exists()
    helper.write_text((P/'tools/next60/qualify_entry.py').read_text().replace(OLD,NEW))
    test=P/'tests/modelopt_next60_retest_launcher_test.py';assert not test.exists()
    source=(P/'tests/modelopt_next60_launcher_test.py').read_text()
    assert source.count("P/'tools/next60/final_launcher.sh'")==1
    test.write_text(source.replace("P/'tools/next60/final_launcher.sh'","P/'outputs/"+NEW+"/run_final.sh'"))
    with(R/'logs/launcher_tests.log').open('x')as log:
        q=subprocess.run([sys.executable,str(test),'-v'],stdout=log,stderr=subprocess.STDOUT,timeout=90)
    assert q.returncode==0 and 'Ran 9 tests' in(R/'logs/launcher_tests.log').read_text()
    tests=dict(status='pass',new_entry_owned_terminal_tests=9,parent_protocol_tests_reused=22,
        collector_byteexact_to_qualified_parent=True,launcher_only_difference='study output directory',
        files_sha256={str(p.relative_to(P)):sha(p)for p in [test,R/'run_final.sh']})
    write(R/'RETEST_TOOL_TESTS.json',tests)
    engines=read(D/'engine_manifest.json')
    plan=dict(status='one_user_requested_repeat_predeclared',reason='User explicitly requested testing this same model again.',
        engines=engines,engine_rebuilt=False,weights_or_precision_changed=False,
        formal_rounds=8,independent_profiles=2,batch=4,contexts=1,launch='graph',minimum_batches_each=400,
        original_result_retained=True,original_candidate_FPS=59.962918619318636,
        original_reference_FPS=59.71698843625187,original_P99_GPU_delta_ms=0.301025390625,
        repeat_count=1,report_all_rounds=True,report_original_and_repeat_separately=True,
        report_pooled_both_sessions=True,no_best_run_selection=True,
        repeat_success_criteria='Original quality gates; pooled repeat candidate FPS >=60; all four paired comparisons faster; GPU and RAW P95/P99 nonregression. Report both-session pooled data as well.',
        no_automatic_deployment=True,no_file_transfer_during_measurement=True,
        quality_reused_after_exact_engine_and_thirteen_library_hash_checks=True,
        parent_result_seal_sha256=sha(S/'RESULT_FROZEN.json'))
    write(R/'RETEST_PLAN.json',plan)
    write(R/'PARENT_RECHECK.json',dict(status='pass',parent_seal_sha256=sha(S/'RESULT_FROZEN.json'),verified_files=len(seal['files_sha256']),copied_inputs=len(prior['board_files'])))
    ready=dict(prior);ready['host_files']={str((D/n).relative_to(P)):h for n,h in prior['board_files'].items()}
    for p in [R/'run_final.sh',R/'RETEST_TOOL_TESTS.json',R/'RETEST_PLAN.json',R/'PARENT_RECHECK.json',Path(__file__),helper,test,S/'RESULT_FROZEN.json']:
        ready['host_files'][str(p.relative_to(P))]=sha(p)
    ready.update(user_requested_repeat=True,parent_study=OLD,full_acceptance_pending=True)
    write(D/'READY_FOR_TERMINAL.json',ready)
    write(R/'WORK_STATE.json',dict(status='retest_prepared_actual_preflight_pending',candidate_engine_sha256=engines['m8_m2unary_l5']['sha256'],formal_started=False,old_entry_must_not_rerun=True))
    print('Repeat prepared:',len(prior['board_files']),'identical board inputs; 9 entry tests passed; old result unchanged.')

if __name__=='__main__':main()
