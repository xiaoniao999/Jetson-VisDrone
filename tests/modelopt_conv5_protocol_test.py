#!/usr/bin/env python3
"""Guard target isolation, stride2 work, exact mapping and the repaired SASS export."""
from pathlib import Path
import csv,io,json,sys,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import modelopt_conv5 as graph
import modelopt_conv5_local as local
import modelopt_conv5_counters as counters
import modelopt_input_pack_local as sampling
R=ROOT/'outputs/modelopt_conv5_20261028_v1'
class Protocol(unittest.TestCase):
    def row(self,layer=None,formal=True):
        return dict(kernel_name='target',nvtx_layer=layer or 'model.5.conv.weight + /model.5/conv/Conv',nvtx_domains=[dict(ranges=['ConcatDiagnostic'] if formal else [])])
    def selector(self):return dict(expected_kernel='target',nvtx_filter=counters.NVTX_TARGET)
    def csv(self):
        f=io.StringIO();w=csv.writer(f);w.writerow(['Kernel Name','target']);w.writerow(['Address','Source'])
        for i in range(16):w.writerow([hex(4096+i*16),['@!PT IMMA.16832.S8.S8 R0, R1, R2, R3;','@UPT UIMAD UR0, UR1, UR2, UR3;','@!UP0 BRA 0x1000;','@P0 SEL R0, R1, R2, P1;'][i%4]])
        return f.getvalue()
    def test_reuses_existing_monitor(self):self.assertIs(local.sampling.monitored_local,sampling.monitored_local)
    def test_real_input_fixed_formal_work(self):
        c=local.command(Path('/study'),dict(engines={'reference':dict(path='/model.engine')}),'reference',Path('/result'))
        for a in ['--loadInputs=images:/study/real_neighborhood/images.bin','--warmUp=2000','--duration=10','--iterations=400','--infStreams=1','--noDataTransfers']:self.assertIn(a,c)
    def test_separate_profile(self):
        c=local.command(Path('/study'),dict(engines={'packed':dict(path='/model.engine')}),'packed',Path('/result'),True)
        for a in ['--separateProfileRun','--duration=0','--iterations=100']:self.assertIn(a,c)
    def test_pair_order_and_original_gate(self):
        self.assertEqual(local.ORDER,['reference','packed','packed','reference']*2);self.assertEqual(local.MIN_REDUCTION_PERCENT,5)
    def test_actual_table_one_candidate_same_geometry(self):
        p=json.loads((R/'candidate_plan.json').read_text());self.assertEqual(p['candidate_count'],1)
        self.assertEqual(p['candidate']['kernel'].replace('tilesize256x128x64_stage4_warpsize4x2x1','tilesize128x256x64_stage4_warpsize2x4x1'),p['reference']['kernel'])
        self.assertEqual(p['key'],'0x267c209091b6794a5cb26e3a8a3a9f98')
    def test_original_graph18_convs(self):
        d=json.loads((R/'graph/derivation.json').read_text());self.assertEqual(len(d['graphs']['neighborhood']['Conv']),18);self.assertEqual(d['shapes'][graph.NEIGHBOR_OUTPUT],[4,768,40,40]);self.assertTrue(d['graphs']['neighborhood']['no_new_QDQ'])
    def test_stride2_valid_taps_independent_enumeration(self):
        valid=sum(0<=2*y-1+dy<80 and 0<=2*x-1+dx<80 for y in range(40) for x in range(40) for dy in range(3) for dx in range(3))
        d=json.loads((R/'graph/derivation.json').read_text())['ledger'];self.assertEqual(valid,119**2);self.assertEqual(d['valid_input_MACs_per_batch'],valid*768*768*4);self.assertEqual(d['MACs_per_batch'],33973862400)
    def test_unique_layer_and_function_binding(self):self.assertEqual(counters.selected_mapping([self.row('other'),self.row()],self.selector()),self.row())
    def test_same_function_wrong_layer_rejected(self):
        with self.assertRaises(ValueError):counters.selected_mapping([self.row('model.2.cv2.conv.weight')],self.selector())
    def test_duplicate_target_rejected(self):
        with self.assertRaises(ValueError):counters.selected_mapping([self.row(),self.row()],self.selector())
    def test_warmup_rejected(self):
        with self.assertRaises(ValueError):counters.selected_mapping([self.row(formal=False)],self.selector())
    def test_wrong_function_rejected(self):
        with self.assertRaises(ValueError):counters.selected_mapping([dict(self.row(),kernel_name='wrong')],self.selector())
    def test_formal_api_and_strict_replay(self):
        c=counters.command(Path('/ncu'),Path('/checker'),Path('/launcher'),Path('/case'),['m'],False,'a(b)',counters.NVTX_TARGET)
        for a,b in [('--profile-from-start','off'),('--import-sass','on'),('--launch-count','1'),('--replay-mode','application'),('--app-replay-mode','strict'),('--app-replay-match','grid'),('--cache-control','none'),('--clock-control','none')]:self.assertEqual(c[c.index(a)+1],b)
    def test_bounded_mapping(self):
        c=counters.command(Path('/ncu'),Path('/checker'),Path('/launcher'),Path('/case'),['m'],True);self.assertEqual(c[c.index('--launch-count')+1],'64')
    def test_full_predicated_csv_sass(self):
        x=counters.parse_sass(self.csv(),'target');self.assertEqual(x['recognized_static_instructions'],16);self.assertEqual(x['static_opcode_counts']['UIMAD'],4);self.assertEqual(x['static_opcode_counts']['SEL'],4)
    def test_noncontiguous_sass_rejected(self):
        with self.assertRaises(ValueError):counters.parse_sass(self.csv().replace('0x1010','0x1018'),'target')
    def test_wrong_kernel_rejected(self):
        with self.assertRaises(ValueError):counters.parse_sass(self.csv(),'wrong')
    def test_real_previous_complete_sass_reused(self):
        q=ROOT/'outputs/modelopt_conv2_20261028_v1/counter_raw_qualified/reference_tensor_schedule/sass.stdout';s=q.read_text();kernel=next(csv.reader(io.StringIO(s)))[1];self.assertEqual(counters.parse_sass(s,kernel)['recognized_static_instructions'],6040)
    def test_csv_export_guard(self):self.assertIn("'--metrics','smsp__inst_executed.sum','--csv'",(ROOT/'tools/modelopt_conv5_counters.py').read_text())
    def test_checker_reused_exact(self):
        import hashlib
        self.assertEqual(hashlib.sha256((R/'build_diagnostic/check_cv2').read_bytes()).hexdigest(),'7c73281027d20b24b574867a8894b4e4a9165a04ea0bea4789d065db7eb62fe9')
    def test_cleanup_ownership(self):
        self.assertFalse(counters.own_runner(['/checker','/e','/in','/other/out','--diagnostic'],Path('/checker'),Path('/case')))
    def test_actual_runtime_single_tactic_change(self):
        raw=R/'native_qualified_pull/correctness_v2'
        a=json.loads((raw/'real_reference.bin.layers.json').read_text())['Layers'];b=json.loads((raw/'real_candidate.bin.layers.json').read_text())['Layers']
        self.assertEqual(len(a),37);self.assertEqual(len(b),37)
        changed=[(x,y) for x,y in zip(a,b) if x!=y];self.assertEqual(len(changed),1)
        self.assertEqual({k for k in changed[0][0] if changed[0][0][k]!=changed[0][1][k]},{'TacticName','TacticValue'})
    def test_actual_one_cache_key_changed(self):
        raw=R/'native_qualified_pull'
        read=lambda n:{x['key']:x for x in json.loads((raw/n/'cache_after.json').read_text())['entries']}
        a,b=read('baseline_locked_v2'),read('candidate_tactic_v2');self.assertEqual(a.keys(),b.keys());self.assertEqual([k for k in a if a[k]!=b[k]],['0x267c209091b6794a5cb26e3a8a3a9f98'])
    def test_actual_four_numerical_groups(self):
        raw=R/'native_qualified_pull/correctness_v2'
        for name,size in [('generated',4915200),('real',4915200),('generated_conv',4915200),('real_conv',4915200)]:
            a=raw/(name+'_reference.bin');b=raw/(name+'_candidate.bin');self.assertEqual(a.read_bytes(),b.read_bytes());self.assertEqual(a.stat().st_size,size)
    def test_actual_bounded_diagnostics(self):
        q=json.loads((R/'diagnostic_bounded/summary.json').read_text());self.assertEqual(q['profile_from_start_required'],'off');self.assertFalse(q['performance_claim'])
        for x in q['cases'].values():self.assertEqual(x['meta']['formal_batches'],1);self.assertGreaterEqual(x['meta']['warm_batches'],50);self.assertGreaterEqual(x['meta']['warm_RAW_seconds'],2)
    def test_hash_integer_normalization_does_not_weaken_binding(self):
        p=json.loads((R/'candidate_plan.json').read_text());self.assertEqual(int(p['candidate']['hash'],16),int('0xafad4a0ea10d6400',16));self.assertNotEqual(int(p['candidate']['hash'],16),int(p['reference']['hash'],16))
if __name__=='__main__':unittest.main()
