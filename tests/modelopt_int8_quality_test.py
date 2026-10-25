#!/usr/bin/env python3
"""Guard explicit INT8 provenance without changing accepted FP16 validation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_int8_board as board
from modelopt_int8_quality import PROFILE, load_qdq_engine


def evidence(root):
    command=['trtexec','--stronglyTyped','--noTF32','--profilingVerbosity=detailed']
    board.write(root/'command.json',command)
    (root/'build.log').write_text('synthetic build log')
    board.write(root/'layers.json', {'Layers':[{'Name':'conv','LayerType':'CaskConvolution',
        'Inputs':[{'Format/Datatype':'Row major linear Int8'}],
        'Outputs':[{'Format/Datatype':'Row major linear Half'}]}]})
    (root/'ENGINE_COMPLETE.txt').write_text('synthetic native build only')
    record=dict(engine_file='model.engine',build_profile=PROFILE,tf32_enabled=False,
                onnx_sha256='qdq',qdq_onnx_sha256='qdq',command=command,
                builder_caller_sha256=board.sha(Path(board.__file__)),
                inspector_int8_compute_layers=[{'name':'conv'}],
                evidence_sha256={n:board.sha(root/n) for n in ['command.json','build.log','layers.json']})
    board.write(root/'engine.json',record)
    return record


class QualityProfileGuards(unittest.TestCase):
    def test_explicit_profile_can_be_read_without_claiming_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); record=evidence(root)
            self.assertEqual(load_qdq_engine(root/'engine.json')[1],record)

    def test_fp16_profile_cannot_be_used_as_int8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); record=evidence(root)
            record['build_profile']='fp16_mixed_fp32_io_no_tf32'
            board.write(root/'engine.json',record)
            with self.assertRaisesRegex(ValueError,'controlled ModelOpt'):
                load_qdq_engine(root/'engine.json')

    def test_tampered_inspector_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); evidence(root)
            (root/'layers.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Build evidence changed'):
                load_qdq_engine(root/'engine.json')

    def test_changed_builder_caller_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); record=evidence(root)
            record['builder_caller_sha256']='changed'
            board.write(root/'engine.json',record)
            with self.assertRaisesRegex(ValueError,'builder caller differs'):
                load_qdq_engine(root/'engine.json')


if __name__=='__main__':
    unittest.main(verbosity=2)
