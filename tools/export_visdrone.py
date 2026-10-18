#!/usr/bin/env python3
"""Export the pinned, trusted community checkpoint as raw FP32 ONNX on CPU."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import tempfile

from visdrone_contract import (MODEL_REVISION, PROJECT, WEIGHTS_SHA256, check_names,
                               check_onnx, default_assets, sha256, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=default_assets())
    parser.add_argument('--output', type=Path, default=PROJECT / 'models/visdrone-yolo26x.onnx')
    args = parser.parse_args()
    weights = args.assets / 'models/yolo26x-visdrone/best.pt'
    if args.output.exists() or args.output.with_suffix('.json').exists():
        parser.error('Output exists; choose a new path, do not overwrite experiment assets')
    if sha256(weights) != WEIGHTS_SHA256:
        parser.error('Checkpoint SHA256 mismatch; refusing to load pickle-based weights')
    version = importlib.metadata.version('ultralytics')
    if version != '8.4.163':
        parser.error('Use pinned ultralytics==8.4.163; export options are version-dependent')
    # Never allow an exporter to install/upgrade dependencies behind our back.
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from ultralytics import YOLO
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Copy only the verified checkpoint, never overwrite the external asset folder.
    with tempfile.TemporaryDirectory(prefix='visdrone-export-', dir=args.output.parent) as directory:
        local = Path(directory) / 'model.pt'
        shutil.copy2(weights, local)
        model = YOLO(str(local), task='detect')
        check_names(model.names)
        # In pinned 8.4.163 nms=None selects raw one-to-many outputs; nms=False
        # instead selects the NMS-free head. This differs from older releases.
        options = dict(format='onnx', device='cpu', imgsz=640, batch=1, dynamic=False,
                       simplify=False, opset=17, quantize=32, nms=None)
        exported = Path(model.export(**options))
        contract = check_onnx(exported)
        shutil.copy2(exported, args.output)
    report = dict(model_repository='dronefreak/visdrone-yolo26x', revision=MODEL_REVISION,
                  weights_sha256=WEIGHTS_SHA256, ultralytics=version, export_options=options,
                  head='raw_one_to_many_external_class_aware_nms', **contract)
    write_json(args.output.with_suffix('.json'), report)
    print(f'PASS: exported and checked VisDrone ONNX: {args.output}')
    print('This is a deliberate raw-head deployment variant, not a reproduction of model-card scores.')


if __name__ == '__main__':
    main()
