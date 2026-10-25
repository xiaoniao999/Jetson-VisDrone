#!/usr/bin/env python3
"""Optional real PyTorch CPU regression against the four fixed ONNX references."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_python import Pipeline, smoke
from trt_quality import new_output
from visdrone_contract import default_assets, write_json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--assets',type=Path,default=default_assets())
parser.add_argument('--bundle',type=Path,default=Path('outputs/image_inputs'))
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
pipeline=Pipeline(args.assets/'models/yolo26x-visdrone/best.pt',
    args.assets/'code/VisDrone-dataset-python-toolkit/scripts/inference.py',device='cpu',require_cuda=False)
output=new_output(args.output)
smoke(pipeline,args.bundle,output)
write_json(output/'run.json',dict(scope='real PyTorch CPU numerical regression, not Jetson performance',
    device='cpu',jetson_gpu_executed=False,settings=pipeline.settings))
(output/'CPU_REGRESSION_COMPLETE.txt').write_text('PASS: four real PyTorch CPU inputs/detections match fixed ONNX references. No GPU benchmark evidence.\n')
print(f'PASS: {output}')
