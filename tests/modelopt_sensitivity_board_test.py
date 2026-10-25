"""Guard high-precision controls and frozen-scale candidates against relabelling."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_sensitivity_board as board
from visdrone_contract import write_json,sha256


def fixture(root):
    command=['trtexec','--stronglyTyped','--noTF32','--skipInference','--memPoolSize=workspace:2048M']
    write_json(root/'command.json',command);(root/'build.log').write_text('synthetic only')
    write_json(root/'layers.json',{'Layers':[dict(Name='conv',LayerType='CaskConvolution',
                Inputs=[{'Format/Datatype':'Int8'}],Outputs=[{'Format/Datatype':'Half'}])]})
    write_json(root/'intervention.json',dict(parent_qdq_sha256=board.PARENT,recalibrated=False,
        retained_initializers_byte_identical=True,remaining_q_pairs=10,identity={'onnx_sha256':'candidate'}))
    r=dict(build_profile=board.INTERVENTION,tf32_enabled=False,onnx_sha256='candidate',
        builder_caller_sha256=sha256(Path(board.__file__)),command=command,
        inspector_int8_compute_layers=board.compute_formats(root/'layers.json'),
        evidence_sha256={n:sha256(root/n) for n in ['command.json','build.log','layers.json','intervention.json']})
    (root/'ENGINE_COMPLETE.txt').write_text('synthetic build only')
    write_json(root/'engine.json',r);return r


class SensitivityIdentityTests(unittest.TestCase):
    def test_separate_intervention_profile_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=fixture(root);self.assertEqual(board.load_engine(root/'engine.json')[1],r)

    def test_candidate_cannot_be_relabelled_as_high_precision_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=fixture(root);r['build_profile']=board.CONTROL;write_json(root/'engine.json',r)
            with self.assertRaisesRegex(ValueError,'precision label'):board.load_engine(root/'engine.json')

    def test_inspector_counts_cannot_be_changed_in_record_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=fixture(root);r['inspector_int8_compute_layers']=[];write_json(root/'engine.json',r)
            with self.assertRaisesRegex(ValueError,'compute-format'):board.load_engine(root/'engine.json')

    def test_changed_intervention_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);(root/'intervention.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'evidence changed'):board.load_engine(root/'engine.json')


if __name__=='__main__':unittest.main(verbosity=2)
