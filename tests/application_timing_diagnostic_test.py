#!/usr/bin/env python3
"""Evidence protection and independent clock diagnostics; no GPU needed."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('diag',PROJECT/'tools/diagnose_application_timing.py')
diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)

class DiagnosticGuards(unittest.TestCase):
 def test_cpu_and_cuda_clocks_cannot_hide_each_other(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'probe.csv';r=dict(call_index=0,raw_start_ns=0,raw_end_ns=35000000,
     mono_start_ns=0,mono_end_ns=35000000,realtime_start_ns=0,realtime_end_ns=35000000,
     cpu_start=0,cpu_end=1,wall_ms=35,input_stage_ms=1,inference_ms=34.1,d2h_ms=.1,
     event_total_ms=35.2,markers=1,gpu0_ns=1,gpu1_ns=1000001,gpu2_ns=35000001,gpu3_ns=35001001)
   with p.open('w') as f:w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerow(r)
   s=diag.analyze_probe(p,Path(tmp)/'summary.json',warmup=0,count=1)
   self.assertEqual(s['event_exceeds_raw_count'],1)
   self.assertEqual(s['event_exceeds_wall_count'],1)
   self.assertFalse(s['historical_cause_resolved'])
   self.assertEqual(s['cpu_migrations'],1)

 def test_tampered_historical_evidence_rejected_before_analysis(self):
  with tempfile.TemporaryDirectory() as tmp:
   r=Path(tmp);(r/'artifact').write_text('before')
   (r/'artifact_sha256.json').write_text(json.dumps({'artifact':diag.digest(r/'artifact')}))
   (r/'artifact').write_text('after')
   with self.assertRaisesRegex(ValueError,'Historical artifact changed'):
    diag.historical(r,r/'review')
   self.assertFalse((r/'review').exists())

 def test_marker_order_is_required(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'probe.csv';r=dict(call_index=0,raw_start_ns=0,raw_end_ns=3,
     mono_start_ns=0,mono_end_ns=3,realtime_start_ns=0,realtime_end_ns=3,
     cpu_start=0,cpu_end=0,wall_ms=1,input_stage_ms=1,inference_ms=1,d2h_ms=1,
     event_total_ms=3,markers=1,gpu0_ns=2,gpu1_ns=1,gpu2_ns=3,gpu3_ns=4)
   with p.open('w') as f:w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerow(r)
   with self.assertRaisesRegex(ValueError,'not monotonic'):
    diag.analyze_probe(p,Path(tmp)/'out',warmup=0,count=1)

if __name__=='__main__':unittest.main()
