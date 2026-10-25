#!/usr/bin/env python3
"""Long-run guards: never promote partial quality, invented windows or bad timing."""
from pathlib import Path
import sys,tempfile,json,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_long_run as m

def gate():
 return dict(scope='frozen_current_native_testdev',image_count=1610,
  fresh_fp16_equivalence_pass=True,fresh_fp16_ap_delta_pp=.01,
  counts={x:1610 for x in ['fresh_fp16','A','B']},
  smoke_input_max_abs={x:[0]*8 for x in ['fresh_fp16','A','B']},
  comparisons={'B':dict(AP_delta_pp=-.4,AP50_delta_pp=-.5,class_AP_delta_pp=[-.4]*10)})

class LongRunGuards(unittest.TestCase):
 def test_user_shortened_duration_and_disjoint_windows(self):
  self.assertEqual([x[2] for x in m.ORDER],[900,1800,900])
  self.assertEqual(sum(x[2] for x in m.ORDER),3600)
  self.assertTrue(all(x[2]>=2*300 for x in m.ORDER))

 def test_full_native_heldout_quality_required(self):
  for patch in [dict(scope='current_native_full_val'),dict(image_count=8)]:
   g=gate();g.update(patch)
   with self.assertRaises(ValueError):m.validate_gate(g)

 def test_B_each_class_and_FP16_equivalence(self):
  g=gate();m.validate_gate(g);g['comparisons']['B']['class_AP_delta_pp'][0]=-2.0001
  with self.assertRaises(ValueError):m.validate_gate(g)
  g=gate();g['fresh_fp16_ap_delta_pp']=.1001
  with self.assertRaises(ValueError):m.validate_gate(g)

 def test_all_bookkeeping_might_precede_any_request(self):
  durations=[100]*20;found,slack=m.safe_indices(durations,3000,0,2000)
  self.assertAlmostEqual(slack,1000.01)
  self.assertEqual(found,[3,4,5,6])

 def test_partial_or_unbounded_window_rejected(self):
  for values,loop,start,end in [([1000],900,0,900),([1000],1000,0,500),([1000],1000,0,1001)]:
   with self.assertRaises(ValueError):m.safe_indices(values,loop,start,end)

 def test_strict_tolerance_and_every_failure_retained(self):
  base=[dict(request_index=str(i),inference_ms='35',d2h_ms='.1',transfer_inference_ms='36') for i in range(3)]
  cuda=[dict(request_index=str(i),input_stage_ms=x) for i,x in enumerate(['1','0.9','1.1'])]
  bad=m.strict_failures(base,cuda)
  self.assertEqual([x['request'] for x in bad],[0,2])
  self.assertGreater(bad[0]['gap_ms'],.01)

 def test_raw_tamper_rejected_before_success(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'raw').write_text('first')
   (root/'artifact_sha256.json').write_text(json.dumps({'raw':m.vc.sha256(root/'raw')}))
   (root/'raw').write_text('changed')
   with self.assertRaisesRegex(ValueError,'Raw artifact changed'):m.audit(root,root/'review')
   self.assertFalse((root/'review').exists())

if __name__=='__main__':unittest.main()
