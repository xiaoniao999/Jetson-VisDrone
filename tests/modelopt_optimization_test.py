"""Clock bounds and single-factor reporting must not hide failures or overlap."""
from pathlib import Path
import sys,unittest,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_optimization import reconcile,validate_plan

def fixture():
    mbase=10**9;rbase=2*10**9;rows=[];clocks=[]
    for i in range(400):
        a=mbase+(i//2)*50000000;b=a+49000000;r0=rbase+(a-mbase);r1=r0+49000000
        rows.append(dict(job=str(i),context=str(i%2),submit_monotonic_ns=str(a),complete_monotonic_ns=str(b),gpu_batch_ms='48',host_batch_ms='48.9998',host_monotonic_batch_ms='49'))
        clocks.append(dict(job=str(i),context=str(i%2),mono_start_ns=str(a),mono_end_ns=str(b),raw_start_ns=str(r0),raw_end_ns=str(r1),raw_start_inner_ns=str(r0+100),raw_end_inner_ns=str(r1-100),cnt_start=str(r0+50),cnt_end=str(r1-50),cnt_hz='1000000000',event_ms='48',event_repeat_ms='48',adjtimex_return='0',after_completion_query='0',launch_api_ms='.1',frequency_scaled_ppm='0',offset='0',status='8193'))
    q=dict(scope='device_resident_optimization_not_video',batch=4,contexts=2,measured_batches=400,measured_images=1600,engine_load_count=1,poll_sleep_us=50,
        warmup_batches=50,warmup_ms=2000,formal_start_monotonic_ns=mbase,formal_end_monotonic_ns=mbase+10**10,
        formal_start_raw_ns=rbase,formal_end_raw_ns=rbase+10**10,duration_ms=10000,raw_duration_ms=10000,
        completed_images_per_second=160,raw_completed_images_per_second=160,monotonic_completed_images_per_second=160,monotonic_duration_ms=10000,timing_version=2,timing_primary='CLOCK_MONOTONIC_RAW; MONOTONIC retained as secondary diagnostic',nvtx_verbosity='none',profiler_enabled=False,cuda_graph=False,launch_mode='enqueue',trace_range='off',paired_clocks=True,
        engine_aux_streams_per_context=0,engine_context_device_memory_requirement_bytes=1048576)
    return q,rows,clocks

class OptimizationTests(unittest.TestCase):
    def test_graph_only_changes_qualified_launch_mode(self):
        q,r,c=fixture();q.update(cuda_graph=True,launch_mode='graph');a=reconcile(q,r,c)
        self.assertEqual(a['completed_images_per_second'],160);self.assertEqual(a['raw_completed_images_per_second'],160)
        self.assertEqual(a['gpu_batch_span_ms']['mean_ms'],48)
    def test_RAW_physical_violation_is_never_waived(self):
        q,r,c=fixture();r[0]['gpu_batch_ms']='49.02';c[0].update(event_ms='49.02',event_repeat_ms='49.02')
        a=reconcile(q,r,c);self.assertEqual(len(a['strict_interval_failures']),1)
        self.assertGreater(a['strict_interval_failures'][0]['event_minus_RAW_inner_ms'],.01)
    def test_legacy_clock_version_cannot_enter_new_audit(self):
        q,r,c=fixture();q['timing_version']=1
        with self.assertRaisesRegex(ValueError,'RAW-primary'):reconcile(q,r,c)
    def test_launch_flag_cannot_silently_fallback(self):
        q,r,c=fixture();q['cuda_graph']=True
        with self.assertRaisesRegex(ValueError,'Launch/clock'):reconcile(q,r,c)
    def test_lost_clock_row_is_not_ignored(self):
        q,r,c=fixture();c.pop()
        with self.assertRaisesRegex(ValueError,'Incomplete'):reconcile(q,r,c)
    def test_trace_cannot_enter_formal_comparison(self):
        q,r,c=fixture();q['trace_range']='on'
        with self.assertRaisesRegex(ValueError,'Diagnostic trace'):reconcile(q,r,c)
    def test_raw_throughput_cannot_use_event_sum(self):
        q,r,c=fixture();q['raw_completed_images_per_second']=4*1000/48
        with self.assertRaisesRegex(ValueError,'RAW throughput'):reconcile(q,r,c)
    def test_MONOTONIC_observation_retained_when_RAW_containment_passes(self):
        q,r,c=fixture();r[0]['gpu_batch_ms']='49.02';c[0].update(event_ms='49.02',event_repeat_ms='49.02',raw_end_ns=str(2*10**9+49100000),raw_end_inner_ns=str(2*10**9+49099900),cnt_end=str(2*10**9+49099950))
        r[0]['host_batch_ms']='49.0998'
        a=reconcile(q,r,c);self.assertEqual(len(a['strict_interval_failures']),0);self.assertEqual(a['secondary_MONOTONIC_violation_count'],1)
        self.assertIn('fits tight',a['host_clock_observations'][0]['classification']);self.assertFalse(a['host_clock_observations'][0]['NTP_cause_proven'])
    def test_wide_clock_read_bracket_cannot_claim_cause(self):
        q,r,c=fixture();r[0]['gpu_batch_ms']='49.02';c[0].update(event_ms='49.02',event_repeat_ms='49.02',raw_end_ns=str(2*10**9+49200000),raw_end_inner_ns=str(2*10**9+49000000),cnt_end=str(2*10**9+49199950))
        r[0]['host_batch_ms']='48.9999'
        a=reconcile(q,r,c);self.assertIn('Not explained',a['host_clock_observations'][0]['classification']);self.assertEqual(len(a['strict_interval_failures']),1)
    def test_repeated_event_or_completion_error_is_retained(self):
        q,r,c=fixture();c[3].update(event_repeat_ms='48.01',after_completion_query='34');a=reconcile(q,r,c)
        self.assertEqual(a['event_repeat_mismatches'],[3]);self.assertEqual(a['completion_query_errors'],[3])
    def test_context_reuse_is_rejected(self):
        q,r,c=fixture();r[2].update(context='1');c[2].update(context='1')
        with self.assertRaisesRegex(ValueError,'reused'):reconcile(q,r,c)
    def test_reversed_raw_bounds_are_rejected(self):
        q,r,c=fixture();c[0]['raw_start_inner_ns']=c[0]['raw_end_ns']
        with self.assertRaisesRegex(ValueError,'RAW inner/outer'):reconcile(q,r,c)
    def plan(self):
        v=dict(label='old_B',launch='enqueue',contexts=1,batch=4);gate=dict(models={'old_B':{'enqueue':dict(quality_pass=True,input_checks_pass=True,context_checks={'1':dict(pass_check=True)})}})
        return dict(timing_policy=dict(version=2,primary='CLOCK_MONOTONIC_RAW',physical_interval_tolerance_ms=.01,MONOTONIC='retained_secondary_observations'),scope='native_one_factor_graph_tiling_not_video',configurations=[v],rounds=[dict(v,id='1'),dict(v,id='2')],quality_gate=gate,minimum_batches=400,minimum_duration_ms=10000,warmup_ms=2000)
    def test_matrix_must_be_complete_and_balanced(self):
        p=self.plan();validate_plan(p);p['rounds'].pop()
        with self.assertRaisesRegex(ValueError,'matrix'):validate_plan(p)
    def test_missing_quality_cannot_be_promoted(self):
        p=self.plan();p['quality_gate']['models']['old_B']['enqueue']['quality_pass']=False
        with self.assertRaisesRegex(ValueError,'quality'):validate_plan(p)

if __name__=='__main__':unittest.main(verbosity=2)
