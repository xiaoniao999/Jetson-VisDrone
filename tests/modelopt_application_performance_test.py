#!/usr/bin/env python3
"""Reject invalid native quality gates and unbalanced paired plans."""
import copy
from pathlib import Path
import sys
import tempfile
import json
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_application_performance as m

def gate():
 return dict(scope='current_native_full_val',image_count=548,fresh_fp16_equivalence_pass=True,
  fresh_fp16_ap_delta_pp=.01,engines={x:x for x in m.LABELS},comparisons={label:{ref:
  dict(AP_delta_pp=-.4,AP50_delta_pp=-.5,class_ap_delta_pp=[-.4]*10)
  for ref in ['legacy_fp16','fresh_fp16']} for label in ['A','B']})

class ApplicationGuards(unittest.TestCase):
 def test_balanced_order(self):
  self.assertEqual(len(m.ORDER),16)
  for label in m.LABELS:
   indices=[i+1 for i,x in enumerate(m.ORDER) if x==label]
   self.assertEqual(len(indices),4);self.assertEqual(sum(indices)/4,8.5)

 def test_each_class_and_both_references_required(self):
  g=gate();m.validate_gate(g)
  g['comparisons']['B']['fresh_fp16']['class_ap_delta_pp'][7]=-2.001
  with self.assertRaisesRegex(ValueError,'quality target failed'):m.validate_gate(g)

 def test_fp16_equivalence_not_int8_tolerance(self):
  g=gate();g['fresh_fp16_ap_delta_pp']=.10001
  with self.assertRaisesRegex(ValueError,'not equivalent'):m.validate_gate(g)

 def test_host_only_or_subset_cannot_gate_native_measurement(self):
  for patch in [dict(scope='host_full_val'),dict(image_count=8),dict(engines={'A':'hash'})]:
   g=gate();g.update(patch)
   with self.assertRaises(ValueError):m.validate_gate(g)

 def test_tampering_rejected_before_result_can_be_accepted(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'plan.json').write_text(json.dumps(dict(labels=m.LABELS,order=m.ORDER,quality_gate=gate())))
   (root/'raw').write_text('original')
   (root/'artifact_sha256.json').write_text(json.dumps({'raw':m.vc.sha256(root/'raw')}))
   (root/'raw').write_text('modified')
   with self.assertRaisesRegex(ValueError,'Raw artifact changed'):m.audit(root,root/'review')
   self.assertFalse((root/'review').exists())

if __name__=='__main__':unittest.main()
