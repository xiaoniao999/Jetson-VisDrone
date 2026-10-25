"""Synthetic paired audit regressions only; never GPU/INT8 measurement evidence."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import fp16_engine_profile_test as pure_seed
import pipeline_benchmark_test as app_seed
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_int8_performance as paired
from visdrone_contract import write_json,sha256
from trt_quality import read_json


def seal(root):
    write_json(root/'artifact_sha256.json',{str(p.relative_to(root)):sha256(p)
        for p in root.rglob('*') if p.is_file() and p.name not in ['artifact_sha256.json','summary.json','PAIRED_MEASUREMENT_COMPLETE.txt']})


def fixture(root):
    pure=root/'pure_seed'; pure_seed.fixture(pure)
    app=root/'app_seed'; app.mkdir(); app_seed.fixture(app)
    output=root/'paired'; output.mkdir()
    (output/'pure').mkdir();(output/'application').mkdir()
    original=read_json(app/'plan.json')
    app_plan={k:original[k] for k in ['warmup','repeat','image_count','requests_per_round','image_filenames','tegrastats_interval_ms']}
    plan=dict(order=paired.ORDER,application=app_plan,runner='/board/runner',pure_tensor='/board/input/scene.input.bin',
              engines={k:dict(path='/board/'+k+'.engine',sha256=k) for k in ['fp16','int8']},quality={'status':'synthetic'})
    write_json(output/'plan.json',plan)
    for n in ['assets_before.json','assets_after.json']:write_json(output/n,{'synthetic':'not actual GPU assets'})
    source_app=app/next(e['path'] for e in original['rounds'] if e['stage']=='fp16')
    for index,label in enumerate(paired.ORDER,1):
        p=output/'pure'/f'{index:02d}_{label}'
        shutil.copytree(pure/'01_baseline',p)
        write_json(p/'command.json',pure_seed.profile.command_for('/board/trtexec','/board/'+label+'.engine',
            Path(plan['pure_tensor']),Path('/board/output')/p.name))
        a=output/'application'/p.name;shutil.copytree(source_app,a)
        write_json(a/'command.json',paired.application_command('/board/runner','/board/'+label+'.engine',
            Path('/board/output')/a.name,[Path('/board/workload')/n for n in app_plan['image_filenames']]))
        for filename in ['power_before.txt','power_after.txt']:(a/filename).write_text('NV Power Mode: 25W\n1\n')
        (a/'timezone.txt').write_text('+0000')
        summary=read_json(a/'session/summary.json')
        start=summary['measured_loop_start_unix_ns']-10**9
        end=summary['measured_loop_end_unix_ns']+10**9
        write_json(a/'execution.json',dict(launch_unix_ns=start,exit_unix_ns=end,
                   launch_monotonic_ns=10**11,exit_monotonic_ns=10**11+end-start,
                   returncode=0,clock_ticks_per_second=100))
        write_json(a/'process_samples.json',[dict(unix_ns=start+i*10**8,monotonic_ns=10**11+i*10**8,
            cpu_ticks=i*5,rss_mib=64.,observed_lifetime_hwm_mib=96.) for i in range((end-start)//10**8+1)])
    seal(output)
    return output


class PairedAuditTests(unittest.TestCase):
    def test_all_scopes_and_labels_are_kept_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fixture(Path(tmp));paired.audit(root)
            result=read_json(root/'summary.json')
            self.assertEqual(len(result['rounds']),16)
            for kind in ['pure','application']:
                for label in ['fp16','int8']:
                    self.assertEqual(result['grouped'][kind][label]['samples'],1600)

    def test_tampered_trace_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fixture(Path(tmp));(root/'pure/01_fp16/times.json').write_text('[]')
            with self.assertRaisesRegex(ValueError,'Raw measurement artifact changed'):
                paired.audit(root)

    def test_wrong_engine_under_a_valid_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fixture(Path(tmp));p=root/'pure/01_fp16/command.json'
            command=read_json(p);command[1]='--loadEngine=/board/int8.engine';write_json(p,command);seal(root)
            with self.assertRaisesRegex(ValueError,'Wrong pure Engine'):
                paired.audit(root)

    def test_partial_pure_review_does_not_accept_application_or_change_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=fixture(base)
            before={str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()}
            output=base/'pure_review';paired.audit(root,output)
            result=read_json(output/'summary.json')
            self.assertEqual(list(result['grouped']),['pure'])
            self.assertEqual(result['status'],'pure_scope_audited_application_not_accepted')
            self.assertFalse((output/'PAIRED_MEASUREMENT_COMPLETE.txt').exists())
            self.assertEqual(before,{str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()})

    def test_partial_review_still_rejects_changed_application_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=fixture(base)
            (root/'application/01_fp16/session/timings.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Raw measurement artifact changed'):
                paired.audit(root,base/'review')


if __name__=='__main__':unittest.main(verbosity=2)
