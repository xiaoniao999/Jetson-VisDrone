"""Protect the actual native arithmetic binding and original neighborhood boundary."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
S=ROOT/'outputs/modelopt_m4_20261030_v1'
spec=importlib.util.spec_from_file_location('sass_math_binding',ROOT/'tools/m4_linear/sass_math_binding.py')
math=importlib.util.module_from_spec(spec);spec.loader.exec_module(math)


class ActualMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text=[v['text'] for v in json.loads((S/'evidence_raw_qualified/native_silu_add96/sass_review.json').read_text())['instructions']]
        cls.expected=math.math_dag(cls.text)['output_words']

    def test_actual_oracle_all_output_expressions_match(self):
        d=json.loads((S/'linear_candidate_v1/numeric/SASS_MATH_BINDING.json').read_text())
        self.assertEqual(d['status'],'pass')
        self.assertEqual(d['full_dag']['output_words'],d['oracle_dag']['output_words'])
        self.assertFalse(d['exact_function_identity'])

    def test_final_multiply_add_operand_mutation_rejected(self):
        text=copy.copy(self.text)
        i=next(i for i in range(len(text)-1,-1,-1) if text[i].startswith('FFMA'))
        text[i]=text[i].rsplit(',',1)[0]+', RZ'
        self.assertNotEqual(math.math_dag(text)['output_words'],self.expected)

    def test_polynomial_threshold_mutation_rejected(self):
        self.assertNotEqual(math.math_dag([x.replace('0.60000002384185791016','0.7') for x in self.text])['output_words'],self.expected)

    def test_rounding_pack_operand_mutation_rejected(self):
        text=copy.copy(self.text)
        i=next(i for i,x in enumerate(text) if x.startswith('F2FP.PACK_AB'))
        text[i]=text[i].rsplit(',',1)[0]+', RZ'
        self.assertNotEqual(math.math_dag(text)['output_words'],self.expected)

    def test_unknown_arithmetic_register_stops(self):
        text=[x.replace('2.8853900432586669922','R255') for x in self.text]
        with self.assertRaises(AssertionError):math.math_dag(text)


class GraphTests(unittest.TestCase):
    def setUp(self):
        import onnx
        self.onnx=onnx
        p=S/'linear_candidate_v1/graphs'
        self.ref=onnx.load(p/'neighborhood_reference.onnx')
        self.new=onnx.load(p/'neighborhood_candidate.onnx')

    def test_all_original19_conv_serialization_unchanged(self):
        a={n.name:n.SerializeToString() for n in self.ref.graph.node if n.op_type=='Conv'}
        b={n.name:n.SerializeToString() for n in self.new.graph.node if n.op_type=='Conv'}
        self.assertEqual(len(a),19);self.assertEqual(a,b)

    def test_original_weights_scales_unchanged(self):
        # Extraction may prune unused constants; every surviving initializer remains exact.
        a={t.name:t.SerializeToString() for t in self.ref.graph.initializer}
        self.assertTrue(all(a[t.name]==t.SerializeToString() for t in self.new.graph.initializer))

    def test_four_plugins_two_bridges_original_concat_q_kept(self):
        self.assertEqual(sum(n.op_type=='VisDroneM4Residual96' for n in self.new.graph.node),4)
        self.assertEqual(sum(n.name.endswith('/OriginalConcatScaleInverseDQ') for n in self.new.graph.node),2)
        a={n.name:n.SerializeToString() for n in self.ref.graph.node if n.op_type in ('Concat','Resize') or (n.op_type=='QuantizeLinear' and '/Concat_' in n.name)}
        b={n.name:n.SerializeToString() for n in self.new.graph.node if n.name in a}
        self.assertEqual(a,b)

    def test_two_source_consumers_and_both_outputs_retained(self):
        names={n.name for n in self.new.graph.node}
        self.assertIn('/model.5/conv/Conv',names);self.assertIn('/model.14/Resize',names)
        self.assertEqual([v.name for v in self.new.graph.output],['cls','neck'])
        self.assertEqual([v.name for v in self.new.graph.input],['a','b'])

    def test_finite_domain_and_actual_exhaustive_receipts(self):
        d=json.loads((S/'linear_candidate_v1/GRAPH_DERIVATION.json').read_text())
        self.assertEqual(len(d['finite_bounds']),4)
        self.assertTrue(all(0<x['conservative_raw_float_bound']<65504 for x in d['finite_bounds']))
        d=json.loads((S/'linear_candidate_v1/native_pull/numeric/EXHAUSTIVE_COMPLETE.json').read_text())
        self.assertEqual(len(d['cases']),28)
        self.assertEqual(d['unique_pairs_per_scale'],63488*256)
        fs=list((S/'linear_candidate_v1/native_pull/numeric').glob('finite*.comparison.json'))
        self.assertEqual(len(fs),28)
        self.assertTrue(all(v['different']==0 for f in fs for v in json.loads(f.read_text())))

    def test_same_shape_wrong_endpoint_not_used(self):
        d=json.loads((S/'linear_candidate_v1/INPUT_LINEAGE_CORRECTION.json').read_text())
        self.assertNotEqual(d['retained_endpoint'],d['required_endpoint'])
        self.assertTrue(d['no_wrong_array_executed'])


if __name__=='__main__':unittest.main()
