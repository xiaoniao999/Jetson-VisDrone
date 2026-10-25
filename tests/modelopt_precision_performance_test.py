"""Reject misleading quality records and changed raw performance evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_precision_performance import quality_gate, audit, HALF, THREE_ORDER


def fixture():
    return dict(status='quality_target_pass', scope='native_jetson_full_val_only',
                engine_sha256='candidate', reference_engine_sha256=HALF,
                candidate_minus_reference_pp=dict(AP=-.4, AP50=-.8),
                per_class={str(i): dict(AP_delta_pp=-1.) for i in range(1,11)})


class PrecisionPerformanceTests(unittest.TestCase):
    def test_three_engine_order_balances_counts_and_temporal_centers(self):
        for label in ['fp16','candidate','comparison']:
            positions=[i+1 for i,v in enumerate(THREE_ORDER) if v==label]
            self.assertEqual(len(positions),4)
            self.assertEqual(sum(positions)/len(positions),6.5)

    def test_claimed_pass_cannot_hide_class_failure(self):
        q=fixture(); q['per_class']['6']['AP_delta_pp']=-2.1
        with self.assertRaisesRegex(ValueError,'contradicts'): quality_gate(q,'candidate')

    def test_host_only_or_wrong_engine_quality_is_rejected(self):
        q=fixture(); q['scope']='host_cuda_screen'
        with self.assertRaisesRegex(ValueError,'native val'): quality_gate(q,'candidate')
        with self.assertRaisesRegex(ValueError,'Engines'): quality_gate(fixture(),'other')

    def test_modified_raw_evidence_is_rejected_before_audit_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'raw').write_text('modified')
            (root/'artifact_sha256.json').write_text(json.dumps({'raw':'not-the-hash'}))
            with self.assertRaisesRegex(ValueError,'Raw measurement changed'): audit(root,root/'review')
            self.assertFalse((root/'review').exists())


if __name__ == '__main__': unittest.main(verbosity=2)
