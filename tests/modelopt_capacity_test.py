"""Capacity accounting must respect overlap, distinct jobs and per-batch latency."""
from pathlib import Path
import sys,unittest,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_capacity import reconcile,stats,validate_plan

def fixture():
    start=1000000000;rows=[]
    for i in range(400):
        c=i%2;a=start+(i//2)*50000000;b=a+49000000
        rows.append(dict(job=str(i),context=str(c),submit_monotonic_ns=str(a),complete_monotonic_ns=str(b),gpu_batch_ms='48',host_batch_ms='49'))
    end=start+10000000000
    q=dict(scope='device_resident_capacity_not_video',batch=4,contexts=2,measured_batches=400,measured_images=1600,
        engine_load_count=1,poll_sleep_us=50,warmup_batches=50,warmup_ms=2000,formal_start_monotonic_ns=start,
        formal_end_monotonic_ns=end,duration_ms=10000,completed_images_per_second=160,
        nvtx_verbosity='none',profiler_enabled=False,cuda_graph=False,
        engine_aux_streams_per_context=0,engine_context_device_memory_requirement_bytes=1048576)
    return q,rows

class CapacityTests(unittest.TestCase):
    def test_overlapping_context_spans_use_completed_wall_throughput(self):
        q,r=fixture();v=reconcile(q,r);self.assertEqual(v['completed_images_per_second'],160)
        self.assertEqual(v['gpu_batch_span_ms']['mean_ms'],48);self.assertFalse(v['video_accepted'])
    def test_duplicate_completed_job_rejected(self):
        q,r=fixture();r[1]['job']='0'
        with self.assertRaisesRegex(ValueError,'Missing/duplicate'):reconcile(q,r)
    def test_inflight_context_reuse_rejected(self):
        q,r=fixture();r[2]['submit_monotonic_ns']=r[0]['submit_monotonic_ns'];r[2]['host_batch_ms']='99'
        with self.assertRaisesRegex(ValueError,'reused'):reconcile(q,r)
    def test_timing_anomaly_is_retained_without_tolerance_change(self):
        q,r=fixture();r[0]['gpu_batch_ms']='49.02';v=reconcile(q,r)
        self.assertEqual(len(v['strict_interval_failures']),1)
    def test_p99_uses_nearest_rank(self):self.assertEqual(stats(list(range(1,101)))['p99_ms'],99)
    def test_diagnostic_markers_cannot_enter_formal_capacity(self):
        q,r=fixture();q['nvtx_verbosity']='detailed'
        with self.assertRaisesRegex(ValueError,'Instrumented'):reconcile(q,r)
    def matrix(self):
        labels=['fresh_fp16','A','B'];gate={'models':{label:{str(b):dict(input_checks_pass=True,
            context_smoke_checked=True,quality_pass=True,context_checks={str(c):dict(pass_check=True)
            for c in [1,2]}) for b in [1,2,4]} for label in labels}}
        order=[dict(label=label,batch=b,contexts=c,quality_pass=True) for b in [1,2,4] for c in [1,2] for label in labels]
        rounds=[dict(v,id=str(i)) for i,v in enumerate(order+list(reversed(order)))]
        return dict(quality_gate=gate,rounds=rounds,diagnostic_quality_failed_allowed=False,
            profiles=[dict(label=label,batch=b) for label in labels for b in [1,2,4]])
    def test_omitted_configuration_cannot_pass_audit(self):
        p=self.matrix();validate_plan(p);p['rounds'].pop()
        with self.assertRaisesRegex(ValueError,'matrix'):validate_plan(p)
    def test_diagnostic_flag_cannot_promote_failed_accuracy(self):
        p=self.matrix();p['diagnostic_quality_failed_allowed']=True
        p['quality_gate']['models']['B']['4']['quality_pass']=False
        with self.assertRaisesRegex(ValueError,'promoted'):validate_plan(p)
        for r in p['rounds']:
            if r['label']=='B' and r['batch']==4:r['quality_pass']=False
        validate_plan(p)
    def test_context_failure_does_not_disqualify_other_context(self):
        p=self.matrix();p['diagnostic_quality_failed_allowed']=True
        p['quality_gate']['models']['A']['2']['context_checks']['2']['pass_check']=False
        for r in p['rounds']:
            if r['label']=='A' and r['batch']==2 and r['contexts']==2:r['quality_pass']=False
        validate_plan(p)

if __name__=='__main__':unittest.main(verbosity=2)
